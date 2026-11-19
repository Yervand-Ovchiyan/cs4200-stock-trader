"""
app.py  -  CS 4200 Class Project, The Stock Trader

One window that runs the whole pipeline:

    load prices + news  ->  features and a continuous return label
    ->  train / validation / test split with the embargo
    ->  normalize on training stats only
    ->  train the neural network, watch the loss
    ->  compare baseline vs Assignment 2 forest vs the network
    ->  score sentiment on recent headlines
    ->  rank, allocate the cash
    ->  plan the cheapest trades with the Assignment 1 search
    ->  explain the plan in plain English

Run it:
    python app.py

Needs: pandas, numpy, scipy, scikit-learn
tkinter ships with most Python installs. If you get 'No module named
tkinter':
  Windows / Mac python.org build: already included
  Debian/Ubuntu:  sudo apt-get install python3-tk
  Fedora:         sudo dnf install python3-tkinter

WHO WROTE WHAT
Stages 1 to 6 and this window are mine (trader_core.py, models.py,
planner_core.py, app.py). Stages 6 to 9 are my partner's and live
behind partner_api.py. This file never calls their internals, only the
four functions in that module, so either of us can work without
breaking the other.
"""

import sys
import threading
import traceback

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext
except ModuleNotFoundError:
    print("tkinter is not installed.\n"
          "  Debian/Ubuntu:  sudo apt-get install python3-tk\n"
          "  Fedora:         sudo dnf install python3-tkinter\n"
          "  Windows / Mac:  use the python.org installer, it is included.")
    sys.exit(1)

import pipeline
import trader_core as tc


MONO = ("Courier New", 10)


# ==========================================================================
# a tiny loss plot, drawn by hand
# ==========================================================================

class LossCanvas(tk.Canvas):
    """
    Training and validation loss, two lines, drawn on a plain Canvas.

    I am not pulling in matplotlib just for this. It would be one more
    thing for the grader to install and one more thing to go wrong on a
    machine that is not mine.
    """

    def __init__(self, parent, **kw):
        super().__init__(parent, height=220, bg="white",
                         highlightthickness=1, highlightbackground="#bbb", **kw)
        self.history = []
        self.bind("<Configure>", lambda e: self.redraw())

    def reset(self):
        self.history = []
        self.redraw()

    def push(self, epoch, train_loss, val_loss):
        self.history.append((epoch, train_loss, val_loss))

    def redraw(self):
        self.delete("all")
        w = self.winfo_width() or 600
        h = self.winfo_height() or 220
        pad_l, pad_r, pad_t, pad_b = 62, 12, 14, 26

        if len(self.history) < 2:
            self.create_text(w // 2, h // 2, text="loss curve appears here "
                             "once training starts", fill="#888")
            return

        xs = [p[0] for p in self.history]
        ys = [p[1] for p in self.history] + [p[2] for p in self.history]
        x_lo, x_hi = min(xs), max(xs)
        y_lo, y_hi = min(ys), max(ys)
        if y_hi - y_lo < 1e-12:
            y_hi = y_lo + 1e-12

        def sx(x):
            return pad_l + (x - x_lo) / max(x_hi - x_lo, 1) * (w - pad_l - pad_r)

        def sy(y):
            return pad_t + (1 - (y - y_lo) / (y_hi - y_lo)) * (h - pad_t - pad_b)

        # frame and y labels
        self.create_rectangle(pad_l, pad_t, w - pad_r, h - pad_b, outline="#ccc")
        for frac in (0.0, 0.5, 1.0):
            val = y_lo + frac * (y_hi - y_lo)
            y = sy(val)
            self.create_line(pad_l, y, w - pad_r, y, fill="#eee")
            self.create_text(pad_l - 5, y, anchor="e", text=f"{val:.5f}",
                             font=("Courier New", 7), fill="#666")

        self.create_text(pad_l, h - 10, anchor="w", text=f"epoch {x_lo}",
                         font=("Courier New", 7), fill="#666")
        self.create_text(w - pad_r, h - 10, anchor="e", text=f"epoch {x_hi}",
                         font=("Courier New", 7), fill="#666")

        for idx, color, label in ((1, "#1f6fb4", "train"), (2, "#c2410c", "validation")):
            pts = []
            for p in self.history:
                pts += [sx(p[0]), sy(p[idx])]
            self.create_line(*pts, fill=color, width=2, smooth=False)
            self.create_text(w - pad_r - 8, pad_t + 8 + (idx - 1) * 14,
                             anchor="e", text=label, fill=color,
                             font=("Courier New", 8))

        # mark the best validation epoch, which is the one we keep
        best = min(self.history, key=lambda p: p[2])
        bx = sx(best[0])
        self.create_line(bx, pad_t, bx, h - pad_b, fill="#999", dash=(3, 3))
        self.create_text(bx + 4, pad_t + 4, anchor="nw",
                         text=f"best @ {best[0]}", fill="#555",
                         font=("Courier New", 8))


# ==========================================================================
# a table that is just a Treeview with sane defaults
# ==========================================================================

def make_table(parent, columns, widths=None, height=8):
    widths = widths or {}
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(frame, columns=columns, show="headings", height=height)
    for c in columns:
        tree.heading(c, text=c.replace("_", " "))
        tree.column(c, width=widths.get(c, 110), anchor="center")
    sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=sb.set)
    tree.pack(side="left", fill="both", expand=True)
    sb.pack(side="left", fill="y")
    return frame, tree


def fill_table(tree, rows, formatter=None):
    for item in tree.get_children():
        tree.delete(item)
    for r in rows:
        tree.insert("", "end", values=formatter(r) if formatter else r)


# ==========================================================================
# the window
# ==========================================================================

class TraderApp:

    def __init__(self, root):
        self.root = root
        root.title("Stock Trader  -  CS 4200 Class Project")
        root.geometry("1180x840")
        root.minsize(1020, 700)

        # everything the run produces, held so tabs can read it
        self.prices = None
        self.news = None
        self.feat = None
        self.result = None

        self._build_controls()
        self._build_tabs()
        self._build_status()

        self.log("Load a price file and a news file, then press Run pipeline.\n"
                 "Every stage prints here as it finishes.\n")

    # ---------------------------------------------------------------- setup
    def _build_controls(self):
        pad = {"padx": 5, "pady": 3}
        box = ttk.LabelFrame(self.root, text="Setup")
        box.pack(fill="x", padx=10, pady=(10, 4))

        # --- files
        ttk.Label(box, text="Price history:").grid(row=0, column=0, sticky="w", **pad)
        self.price_path = tk.StringVar(value="(none loaded)")
        ttk.Label(box, textvariable=self.price_path, width=44, relief="sunken",
                  anchor="w").grid(row=0, column=1, columnspan=3, sticky="we", **pad)
        ttk.Button(box, text="Load prices...", command=self.on_load_prices)\
            .grid(row=0, column=4, sticky="we", **pad)

        ttk.Label(box, text="News source:").grid(row=1, column=0, sticky="w", **pad)
        self.news_path = tk.StringVar(value="(none loaded)")
        ttk.Label(box, textvariable=self.news_path, width=44, relief="sunken",
                  anchor="w").grid(row=1, column=1, columnspan=3, sticky="we", **pad)
        ttk.Button(box, text="Load news...", command=self.on_load_news)\
            .grid(row=1, column=4, sticky="we", **pad)

        # --- split dates
        ttk.Label(box, text="Validation starts:").grid(row=2, column=0, sticky="w", **pad)
        self.val_start = tk.StringVar(value="2024-07-01")
        ttk.Entry(box, textvariable=self.val_start, width=14)\
            .grid(row=2, column=1, sticky="w", **pad)

        ttk.Label(box, text="Test starts:").grid(row=2, column=2, sticky="e", **pad)
        self.test_start = tk.StringVar(value="2025-01-01")
        ttk.Entry(box, textvariable=self.test_start, width=14)\
            .grid(row=2, column=3, sticky="w", **pad)

        # --- network
        ttk.Label(box, text="Hidden layers:").grid(row=3, column=0, sticky="w", **pad)
        self.hidden = tk.StringVar(value="32, 16")
        ttk.Entry(box, textvariable=self.hidden, width=14)\
            .grid(row=3, column=1, sticky="w", **pad)

        ttk.Label(box, text="Learning rate:").grid(row=3, column=2, sticky="e", **pad)
        self.lr = tk.StringVar(value="0.001")
        ttk.Entry(box, textvariable=self.lr, width=14)\
            .grid(row=3, column=3, sticky="w", **pad)

        ttk.Label(box, text="Epochs:").grid(row=4, column=0, sticky="w", **pad)
        self.epochs = tk.StringVar(value="200")
        ttk.Entry(box, textvariable=self.epochs, width=14)\
            .grid(row=4, column=1, sticky="w", **pad)

        ttk.Label(box, text="Forest trees / depth:").grid(row=4, column=2, sticky="e", **pad)
        forest_row = ttk.Frame(box)
        forest_row.grid(row=4, column=3, sticky="w", **pad)
        self.trees = tk.StringVar(value="200")
        self.depth = tk.StringVar(value="5")
        ttk.Entry(forest_row, textvariable=self.trees, width=6).pack(side="left")
        ttk.Entry(forest_row, textvariable=self.depth, width=6).pack(side="left", padx=(4, 0))

        # --- portfolio
        ttk.Label(box, text="Sentiment weight:").grid(row=5, column=0, sticky="w", **pad)
        self.sent_weight = tk.StringVar(value="0.05")
        ttk.Entry(box, textvariable=self.sent_weight, width=14)\
            .grid(row=5, column=1, sticky="w", **pad)

        ttk.Label(box, text="Stocks to pick (N):").grid(row=5, column=2, sticky="e", **pad)
        self.top_n = tk.StringVar(value="5")
        ttk.Entry(box, textvariable=self.top_n, width=14)\
            .grid(row=5, column=3, sticky="w", **pad)

        ttk.Label(box, text="Cash available ($):").grid(row=6, column=0, sticky="w", **pad)
        self.cash = tk.StringVar(value="10000")
        ttk.Entry(box, textvariable=self.cash, width=14)\
            .grid(row=6, column=1, sticky="w", **pad)

        ttk.Label(box, text="Fee per trade ($):").grid(row=6, column=2, sticky="e", **pad)
        self.fee = tk.StringVar(value="5.00")
        ttk.Entry(box, textvariable=self.fee, width=14)\
            .grid(row=6, column=3, sticky="w", **pad)

        ttk.Label(box, text="Share tolerance (%):").grid(row=7, column=0, sticky="w", **pad)
        self.tolerance = tk.StringVar(value="5")
        ttk.Entry(box, textvariable=self.tolerance, width=14)\
            .grid(row=7, column=1, sticky="w", **pad)

        ttk.Label(box, text="Max LLM calls:").grid(row=7, column=2, sticky="e", **pad)
        self.max_calls = tk.StringVar(value="300")
        ttk.Entry(box, textvariable=self.max_calls, width=14)\
            .grid(row=7, column=3, sticky="w", **pad)

        # --- the toggle and the button
        self.use_llm = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Use the LLM (off = offline mode, "
                                  "sentiment is 0.0 everywhere)",
                        variable=self.use_llm)\
            .grid(row=8, column=0, columnspan=4, sticky="w", **pad)

        self.run_btn = ttk.Button(box, text="Run pipeline", command=self.on_run)
        self.run_btn.grid(row=8, column=4, sticky="we", **pad)

        box.columnconfigure(1, weight=1)
        box.columnconfigure(3, weight=1)

    def _build_tabs(self):
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=10, pady=4)
        self.nb = nb

        # --- tab 1: the running log of every stage
        t1 = ttk.Frame(nb)
        nb.add(t1, text="1. Pipeline")
        self.logbox = scrolledtext.ScrolledText(t1, wrap="word", font=MONO)
        self.logbox.pack(fill="both", expand=True, padx=6, pady=6)

        # --- tab 2: training
        t2 = ttk.Frame(nb)
        nb.add(t2, text="2. Training")
        ttk.Label(t2, text="Training and validation loss, one point per epoch. "
                           "The dashed line is the epoch the weights get rolled "
                           "back to.").pack(anchor="w", padx=8, pady=(8, 2))
        self.loss_canvas = LossCanvas(t2)
        self.loss_canvas.pack(fill="x", padx=8, pady=(0, 8))

        ttk.Label(t2, text="Model comparison on the test set").pack(anchor="w", padx=8)
        cmp_frame, self.cmp_tree = make_table(
            t2, ("model", "rmse", "direction_acc", "rank_corr"),
            {"model": 420, "rmse": 120, "direction_acc": 140, "rank_corr": 120},
            height=6)
        cmp_frame.pack(fill="both", expand=True, padx=8, pady=(2, 4))

        self.verdict = tk.StringVar(value="")
        ttk.Label(t2, textvariable=self.verdict, wraplength=1100,
                  foreground="#444").pack(anchor="w", padx=8, pady=(0, 8))

        # --- tab 3: predictions and sentiment
        t3 = ttk.Frame(nb)
        nb.add(t3, text="3. Predictions + sentiment")
        ttk.Label(t3, text="Every stock on the decision day: what the network "
                           "expects it to return, what the LLM made of its "
                           "recent headlines, and the blended score they get "
                           "ranked by.").pack(anchor="w", padx=8, pady=(8, 2))
        pred_frame, self.pred_tree = make_table(
            t3, ("rank", "ticker", "price", "pred_return", "sentiment",
                 "score", "reason"),
            {"rank": 55, "ticker": 80, "price": 90, "pred_return": 110,
             "sentiment": 100, "score": 100, "reason": 380},
            height=16)
        pred_frame.pack(fill="both", expand=True, padx=8, pady=6)

        # --- tab 4: portfolio and trades
        t4 = ttk.Frame(nb)
        nb.add(t4, text="4. Portfolio + trades")
        ttk.Label(t4, text="Goal portfolio").pack(anchor="w", padx=8, pady=(8, 2))
        port_frame, self.port_tree = make_table(
            t4, ("ticker", "price", "shares", "dollars", "weight",
                 "pred_return", "sentiment"),
            height=7)
        port_frame.pack(fill="x", padx=8)

        self.plan_summary = tk.StringVar(value="")
        ttk.Label(t4, textvariable=self.plan_summary, wraplength=1100,
                  foreground="#444").pack(anchor="w", padx=8, pady=(8, 2))

        ttk.Label(t4, text="Planned trade sequence").pack(anchor="w", padx=8)
        plan_frame, self.plan_tree = make_table(
            t4, ("step", "trade", "cash_after", "holdings_after"),
            {"step": 60, "trade": 160, "cash_after": 130, "holdings_after": 620},
            height=12)
        plan_frame.pack(fill="both", expand=True, padx=8, pady=(2, 8))

        # --- tab 5: the written explanation
        t5 = ttk.Frame(nb)
        nb.add(t5, text="5. Explanation")
        ttk.Label(t5, text="What the LLM wrote").pack(anchor="w", padx=8, pady=(8, 2))
        self.explain_box = scrolledtext.ScrolledText(t5, wrap="word", height=10,
                                                     font=("Segoe UI", 10))
        self.explain_box.pack(fill="both", expand=True, padx=8, pady=(0, 6))

        ttk.Label(t5, text="The exact prompt it was sent. Every number in the "
                           "paragraph above has to appear here first. If one "
                           "does not, the model invented it.")\
            .pack(anchor="w", padx=8)
        self.prompt_box = scrolledtext.ScrolledText(t5, wrap="word", height=12,
                                                    font=MONO)
        self.prompt_box.pack(fill="both", expand=True, padx=8, pady=(2, 8))

    def _build_status(self):
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status, relief="sunken",
                  anchor="w").pack(fill="x", side="bottom")

    # ------------------------------------------------------------- helpers
    def log(self, text):
        self.logbox.insert("end", text)
        self.logbox.see("end")

    def clear_log(self):
        self.logbox.delete("1.0", "end")

    def set_status(self, text):
        self.status.set(text)

    # ------------------------------------------------------------- loading
    def on_load_prices(self):
        path = filedialog.askopenfilename(
            title="Select price history CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.prices = tc.load_prices(path)
            self.feat = None          # features have to be rebuilt
            self.price_path.set(path)
            info = tc.basic_info(self.prices)
            self.log(f"\nLoaded prices from {path}\n"
                     f"  stocks:     {info['n_stocks']}\n"
                     f"  rows:       {info['n_rows']:,}\n"
                     f"  date range: {info['start']} to {info['end']}\n")
            self.set_status("Price file loaded.")
        except Exception as e:
            messagebox.showerror("Load failed", str(e))
            self.set_status("Price load failed.")

    def on_load_news(self):
        path = filedialog.askopenfilename(
            title="Select news / headline CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.news = tc.load_headlines(path)
            self.news_path.set(path)
            info = tc.headline_info(self.news)
            per = info["per_ticker"]
            sample = ", ".join(f"{k} {v}" for k, v in list(per.items())[:8])
            self.log(f"\nLoaded news from {path}\n"
                     f"  headlines:  {info['n_headlines']:,}\n"
                     f"  stocks:     {info['n_stocks']}\n"
                     f"  date range: {info['start']} to {info['end']}\n"
                     f"  per stock:  {sample}"
                     f"{' ...' if len(per) > 8 else ''}\n")
            self.set_status("News file loaded.")
        except Exception as e:
            messagebox.showerror("Load failed", str(e))
            self.set_status("News load failed.")

    # ----------------------------------------------------------------- run
    def read_settings(self):
        """Pull every box, check it, and hand back one dict."""
        import pandas as pd

        hidden = tuple(int(x.strip()) for x in self.hidden.get().split(",")
                       if x.strip())
        if not hidden or any(h < 1 for h in hidden):
            raise ValueError("Hidden layers must be positive numbers, "
                             "like: 32, 16")

        s = {
            "val_start": self.val_start.get().strip(),
            "test_start": self.test_start.get().strip(),
            "hidden": hidden,
            "lr": float(self.lr.get()),
            "epochs": int(self.epochs.get()),
            "trees": int(self.trees.get()),
            "depth": int(self.depth.get()),
            "sent_weight": float(self.sent_weight.get()),
            "top_n": int(self.top_n.get()),
            "cash": float(self.cash.get()),
            "fee": float(self.fee.get()),
            "tolerance": float(self.tolerance.get()),
            "max_calls": int(self.max_calls.get()),
            "use_llm": bool(self.use_llm.get()),
        }
        pd.to_datetime(s["val_start"])
        pd.to_datetime(s["test_start"])

        if s["lr"] <= 0 or s["epochs"] < 1:
            raise ValueError("Learning rate must be above 0 and epochs at least 1.")
        if s["top_n"] < 1 or s["cash"] <= 0 or s["fee"] < 0:
            raise ValueError("N and cash must be positive, fee cannot be negative.")
        if not 0 <= s["tolerance"] < 100:
            raise ValueError("Share tolerance has to be between 0 and 100 percent.")
        return s

    def on_run(self):
        if self.prices is None:
            messagebox.showwarning("No prices", "Load a price file first.")
            return
        if self.news is None and not messagebox.askyesno(
                "No news file",
                "No news file is loaded, so sentiment will be 0.0 for every "
                "stock and the LLM half of the project will not show "
                "anything.\n\nRun anyway?"):
            return

        try:
            settings = self.read_settings()
        except Exception as e:
            messagebox.showerror("Bad input", str(e))
            return

        self.run_btn.config(state="disabled")
        self.clear_log()
        self.loss_canvas.reset()
        self.nb.select(0)
        self.set_status("Running...")

        t = threading.Thread(target=self._worker, args=(settings,), daemon=True)
        t.start()

    # ----------------------------------------------------------- the run
    # The nine stages live in pipeline.py. This class only supplies the
    # hooks, and every one of them bounces back onto the UI thread with
    # root.after, because Tkinter widgets cannot be touched from a worker.

    def _worker(self, settings):
        try:
            result = pipeline.run(self.prices, self.news, settings,
                                  hooks=UiHooks(self), feat=self.feat)
            self.feat = result["feat_base"]
            self.result = result
        except Exception as e:
            tb = traceback.format_exc()
            self.ui(self._show_error, str(e), tb)
        finally:
            self.ui(lambda: self.run_btn.config(state="normal"))

    def ui(self, fn, *args):
        """Anything that touches a widget has to go back to the UI thread."""
        self.root.after(0, fn, *args)

    # --------------------------------------------------------- UI updaters
    def _push_loss(self, epoch, train_loss, val_loss):
        self.loss_canvas.push(epoch, train_loss, val_loss)
        # redrawing 200 times would make the window crawl, so every fifth
        if epoch % 5 == 0:
            self.loss_canvas.redraw()

    def _show_comparison(self, rows, verdict):
        fill_table(self.cmp_tree, rows, lambda r: (
            r["model"], f"{r['rmse']:.4f}",
            f"{r['direction']*100:.2f}%", f"{r['rank_corr']:+.3f}"))
        self.verdict.set(verdict)

    def _show_predictions(self, ranked, reasons, date_str):
        rows = []
        for i, (_, r) in enumerate(ranked.iterrows(), 1):
            rows.append((
                i, r["ticker"], f"{r['price']:.2f}",
                f"{r['pred_return']:+.4f}", f"{r['sentiment']:+.2f}",
                f"{r['score']:+.4f}",
                reasons.get((r["ticker"], date_str), "")))
        fill_table(self.pred_tree, rows)

    def _show_portfolio(self, portfolio):
        fill_table(self.port_tree, [
            (r["ticker"], f"{r['price']:.2f}", int(r["shares"]),
             f"{r['dollars']:.2f}", f"{r['weight']:.3f}",
             f"{r['pred_return']:+.4f}", f"{r['sentiment']:+.2f}")
            for _, r in portfolio.iterrows()])

    def _show_plan(self, plan_rows, summary, total_fee):
        fill_table(self.plan_tree, [
            (r["step"], r["trade"], r["cash_after"], r["holdings_after"])
            for r in plan_rows])

        if summary.get("note"):
            self.plan_summary.set(summary["note"])
        else:
            self.plan_summary.set(
                f"{summary['trades']} trades, ${total_fee:,.2f} in fees. "
                f"{summary['algorithm']} expanded {summary['expanded']:,} "
                f"nodes in {summary['seconds']:.3f}s with a "
                f"{summary['tolerance_pct']}% share tolerance. "
                f"Goal reached: {summary['goal_reached']}.")

    def _show_explanation(self, paragraph, prompt):
        self.explain_box.delete("1.0", "end")
        self.explain_box.insert("1.0", paragraph)
        self.prompt_box.delete("1.0", "end")
        self.prompt_box.insert("1.0", prompt)

    def _show_error(self, msg, tb):
        self.run_btn.config(state="normal")
        self.set_status("Error during run.")
        self.log("\nERROR: " + msg + "\n\n" + tb + "\n")
        messagebox.showerror("Run failed", msg)


class UiHooks(pipeline.Hooks):
    """
    Bridges the pipeline to the window. Nothing in here does any work,
    it only forwards. That is the whole point of keeping pipeline.py
    separate: swap this for PrintHooks and the same run goes to a
    terminal with no display at all.
    """

    def __init__(self, app):
        self.app = app

    def log(self, text):
        self.app.ui(self.app.log, text)

    def status(self, text):
        self.app.ui(self.app.set_status, text)

    def loss_reset(self):
        self.app.ui(self.app.loss_canvas.reset)

    def on_epoch(self, epoch, train_loss, val_loss):
        self.app.ui(self.app._push_loss, epoch, train_loss, val_loss)

    def comparison(self, rows, verdict):
        self.app.ui(self.app._show_comparison, rows, verdict)

    def predictions(self, ranked, reasons, decision_date):
        self.app.ui(self.app._show_predictions, ranked, reasons, decision_date)

    def portfolio(self, portfolio_df):
        self.app.ui(self.app._show_portfolio, portfolio_df)

    def plan(self, plan_rows, summary, total_fee):
        self.app.ui(self.app._show_plan, plan_rows, summary, total_fee)

    def explanation(self, paragraph, prompt):
        self.app.ui(self.app._show_explanation, paragraph, prompt)


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except Exception:
        pass
    TraderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
