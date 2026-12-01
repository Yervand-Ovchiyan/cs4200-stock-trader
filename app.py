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

LAYOUT
  left    settings, grouped in the order you fill them in, Run at the bottom
  top     a stage tracker that lights up as each stage finishes
  middle  four summary cards with the headline numbers of the run
  bottom  tabs with the full detail: log, model, predictions, portfolio
          and trades, explanation

This file never calls into the pipeline's internals. pipeline.run does
the work and reports back through the UiHooks class at the bottom.
"""

import os
import re
import sys
import threading
import traceback

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, font as tkfont
except ModuleNotFoundError:
    print("tkinter is not installed.\n"
          "  Debian/Ubuntu:  sudo apt-get install python3-tk\n"
          "  Fedora:         sudo dnf install python3-tkinter\n"
          "  Windows / Mac:  use the python.org installer, it is included.")
    sys.exit(1)

import llm_client
import pipeline
import trader_core as tc


# ==========================================================================
# look and feel
# ==========================================================================

C = {
    "bg":        "#f4f6f9",   # window background
    "panel":     "#ffffff",   # cards and sidebar
    "border":    "#dde2ea",
    "text":      "#1c2430",
    "muted":     "#6b7686",
    "faint":     "#9aa4b2",
    "accent":    "#2563eb",
    "accent_dk": "#1d4ed8",
    "accent_lt": "#e8effd",
    "good":      "#15803d",
    "good_lt":   "#e8f6ec",
    "bad":       "#b91c1c",
    "bad_lt":    "#fdecec",
    "warn":      "#b45309",
    "warn_lt":   "#fdf4e3",
    "stripe":    "#f8f9fb",
    "train":     "#2563eb",
    "val":       "#ea580c",
}


def pick_fonts(root):
    """Use the platform's own UI font so the window looks native."""
    have = set(tkfont.families(root))

    def first(*names):
        return next((n for n in names if n in have), "TkDefaultFont")

    ui = first("Helvetica Neue", "Segoe UI", "SF Pro Text", "Inter",
               "Ubuntu", "DejaVu Sans", "Helvetica", "Arial")
    mono = first("Menlo", "Consolas", "SF Mono", "DejaVu Sans Mono",
                 "Courier New")
    return {
        "ui": (ui, 12), "small": (ui, 11), "tiny": (ui, 10),
        "bold": (ui, 12, "bold"), "h2": (ui, 13, "bold"),
        "title": (ui, 18, "bold"), "big": (ui, 20, "bold"),
        "para": (ui, 14), "mono": (mono, 11), "mono_s": (mono, 10),
    }


def setup_style(root, F):
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    root.configure(bg=C["bg"])
    style.configure(".", background=C["bg"], foreground=C["text"],
                    font=F["ui"], bordercolor=C["border"],
                    focuscolor=C["accent"])
    style.configure("Panel.TFrame", background=C["panel"])
    style.configure("TLabel", background=C["bg"])
    style.configure("Panel.TLabel", background=C["panel"])
    style.configure("Hint.TLabel", background=C["panel"],
                    foreground=C["muted"], font=F["tiny"])
    style.configure("Muted.TLabel", foreground=C["muted"], font=F["small"])

    style.configure("TEntry", fieldbackground="#ffffff", padding=(6, 4),
                    bordercolor=C["border"], lightcolor=C["border"],
                    darkcolor=C["border"])
    style.map("TEntry", bordercolor=[("focus", C["accent"])],
              lightcolor=[("focus", C["accent"])])

    style.configure("TButton", padding=(10, 5), background="#ffffff",
                    bordercolor=C["border"], lightcolor="#ffffff",
                    darkcolor="#ffffff")
    style.map("TButton", background=[("active", C["accent_lt"])])

    style.configure("Accent.TButton", font=F["h2"], padding=(12, 10),
                    background=C["accent"], foreground="#ffffff",
                    bordercolor=C["accent"], lightcolor=C["accent"],
                    darkcolor=C["accent"])
    style.map("Accent.TButton",
              background=[("disabled", "#9db5ec"), ("active", C["accent_dk"])],
              foreground=[("disabled", "#eef2fb")])

    style.configure("Panel.TCheckbutton", background=C["panel"], font=F["ui"])
    style.map("Panel.TCheckbutton", background=[("active", C["panel"])])

    style.configure("TNotebook", background=C["bg"], borderwidth=0,
                    tabmargins=(0, 4, 0, 0))
    style.configure("TNotebook.Tab", padding=(16, 7), font=F["ui"],
                    background=C["bg"], foreground=C["muted"],
                    bordercolor=C["border"])
    style.map("TNotebook.Tab",
              background=[("selected", C["panel"])],
              foreground=[("selected", C["accent"])],
              font=[("selected", F["bold"])])

    style.configure("Treeview", rowheight=28, font=F["ui"],
                    background=C["panel"], fieldbackground=C["panel"],
                    bordercolor=C["border"], borderwidth=0)
    style.map("Treeview", background=[("selected", C["accent_lt"])],
              foreground=[("selected", C["text"])])
    style.configure("Treeview.Heading", font=F["bold"], padding=(6, 6),
                    background="#eef1f5", foreground=C["text"],
                    bordercolor=C["border"], relief="flat")
    style.map("Treeview.Heading", background=[("active", "#e3e8ef")])

    style.configure("Horizontal.TProgressbar", thickness=6,
                    background=C["accent"], troughcolor="#e3e8ef",
                    bordercolor="#e3e8ef", lightcolor=C["accent"],
                    darkcolor=C["accent"])
    style.configure("Vertical.TScrollbar", background="#e3e8ef",
                    troughcolor=C["panel"], bordercolor=C["panel"],
                    arrowcolor=C["muted"], lightcolor="#e3e8ef",
                    darkcolor="#e3e8ef")


def pct(x, digits=2):
    return f"{x * 100:+.{digits}f}%"


def arrow(x):
    return "▲" if x > 1e-12 else ("▼" if x < -1e-12 else "•")


# ==========================================================================
# small building blocks
# ==========================================================================

class Card(tk.Frame):
    """A white panel with a thin border."""

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=C["panel"], highlightthickness=1,
                         highlightbackground=C["border"], **kw)


class Callout(tk.Label):
    """A tinted message box: info, good, warn or bad."""

    KINDS = {"info": ("accent_lt", "accent_dk"), "good": ("good_lt", "good"),
             "warn": ("warn_lt", "warn"), "bad": ("bad_lt", "bad")}

    def __init__(self, parent, F, **kw):
        super().__init__(parent, justify="left", anchor="w", padx=12, pady=8,
                         font=F["ui"], wraplength=900, **kw)
        self.set("", "info")
        self.bind("<Configure>",
                  lambda e: self.configure(wraplength=max(e.width - 30, 200)))

    def set(self, text, kind="info"):
        bg, fg = self.KINDS[kind]
        self.configure(text=text, bg=C[bg], fg=C[fg])


class StatCard(Card):
    """One headline number with a label above and a note below."""

    def __init__(self, parent, F, title):
        super().__init__(parent, padx=14, pady=10)
        tk.Label(self, text=title.upper(), bg=C["panel"], fg=C["muted"],
                 font=F["tiny"]).pack(anchor="w")
        self.value = tk.Label(self, text="—", bg=C["panel"], fg=C["text"],
                              font=F["big"])
        self.value.pack(anchor="w", pady=(2, 0))
        self.note = tk.Label(self, text=" ", bg=C["panel"], fg=C["muted"],
                             font=F["small"], anchor="w", justify="left")
        self.note.pack(anchor="w", fill="x")

    def set(self, value, note="", color=None):
        self.value.configure(text=value, fg=color or C["text"])
        self.note.configure(text=note or " ")


class StageTracker(tk.Frame):
    """
    The pipeline as a row of steps. Each step goes grey -> blue (running)
    -> green (done). Clicking a step opens the tab that shows its output.
    """

    # (key from the "=== Stage X" log line, label, tab index to open)
    STAGES = [("1", "Load", 0), ("2", "Features", 0), ("3", "Split", 0),
              ("6", "Sentiment", 2), ("4", "Normalize", 0), ("5", "Train", 1),
              ("5b", "Compare", 1), ("7", "Rank", 2), ("8", "Plan", 3),
              ("9", "Explain", 4)]

    def __init__(self, parent, F, on_click):
        super().__init__(parent, bg=C["bg"])
        self.F = F
        self.pills = {}
        self.state = {}
        for i, (key, label, tab) in enumerate(self.STAGES):
            if i:
                tk.Label(self, text="›", bg=C["bg"], fg=C["faint"],
                         font=F["ui"]).pack(side="left", padx=1)
            pill = tk.Label(self, text=label, font=F["small"], padx=9, pady=3,
                            cursor="hand2")
            pill.pack(side="left")
            pill.bind("<Button-1>", lambda e, t=tab: on_click(t))
            self.pills[key] = pill
        self.reset()

    def _paint(self, key, state):
        self.state[key] = state
        bg, fg, mark = {
            "todo": ("#e7ebf0", C["muted"], ""),
            "run":  (C["accent"], "#ffffff", "● "),
            "done": (C["good_lt"], C["good"], "✓ "),
        }[state]
        label = next(l for k, l, _ in self.STAGES if k == key)
        self.pills[key].configure(text=mark + label, bg=bg, fg=fg)

    def reset(self, loaded=False):
        for key, _, _ in self.STAGES:
            self._paint(key, "todo")
        if loaded:
            self._paint("1", "done")

    def start(self, key):
        """Mark key as running and every stage before it as done."""
        if key not in self.pills:
            return 0
        for k, _, _ in self.STAGES:
            if k == key:
                break
            self._paint(k, "done")
        self._paint(key, "run")
        return [k for k, _, _ in self.STAGES].index(key)

    def finish_all(self):
        for key, _, _ in self.STAGES:
            self._paint(key, "done")


class ScrollFrame(tk.Frame):
    """A vertically scrollable frame, for the sidebar on small screens."""

    def __init__(self, parent, width):
        super().__init__(parent, bg=C["panel"])
        self.canvas = tk.Canvas(self, bg=C["panel"], highlightthickness=0,
                                width=width)
        self.bar = ttk.Scrollbar(self, orient="vertical",
                                 command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=C["panel"])
        self._win = self.canvas.create_window((0, 0), window=self.inner,
                                              anchor="nw")
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.bar.pack(side="right", fill="y")

        self.inner.bind("<Configure>", self._update)
        self.canvas.bind("<Configure>", lambda e: (
            self.canvas.itemconfigure(self._win, width=e.width),
            self._update()))
        self.bind_all("<MouseWheel>", self._wheel, add="+")
        self.bind_all("<Button-4>", lambda e: self._scroll(e, -1), add="+")
        self.bind_all("<Button-5>", lambda e: self._scroll(e, 1), add="+")

    def _update(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        fits = self.inner.winfo_reqheight() <= self.canvas.winfo_height()
        if fits:
            self.bar.pack_forget()
            self.canvas.yview_moveto(0)
        elif not self.bar.winfo_ismapped():
            self.bar.pack(side="right", fill="y")

    def _over_me(self, e):
        w = self.winfo_containing(e.x_root, e.y_root)
        while w is not None:
            if w is self:
                return True
            w = w.master
        return False

    def _wheel(self, e):
        if not self._over_me(e) or not self.bar.winfo_ismapped():
            return
        step = -e.delta if sys.platform == "darwin" else -e.delta // 120
        self.canvas.yview_scroll(int(step), "units")

    def _scroll(self, e, step):
        if self._over_me(e) and self.bar.winfo_ismapped():
            self.canvas.yview_scroll(step, "units")


# ==========================================================================
# a tiny loss plot, drawn by hand
# ==========================================================================

class LossCanvas(tk.Canvas):
    """
    Training and validation loss, two lines, drawn on a plain Canvas.
    No matplotlib, so there is one less thing for the grader to install.
    """

    def __init__(self, parent, F, **kw):
        super().__init__(parent, height=240, bg=C["panel"],
                         highlightthickness=0, **kw)
        self.F = F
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
        h = self.winfo_height() or 240
        pad_l, pad_r, pad_t, pad_b = 78, 18, 30, 30

        if len(self.history) < 2:
            self.create_text(w // 2, h // 2, fill=C["faint"], font=self.F["ui"],
                             text="The loss curve draws here while the "
                                  "network trains.")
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

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            val = y_lo + frac * (y_hi - y_lo)
            y = sy(val)
            self.create_line(pad_l, y, w - pad_r, y, fill="#eef1f5")
            self.create_text(pad_l - 8, y, anchor="e", text=f"{val:.5f}",
                             font=self.F["mono_s"], fill=C["muted"])
        self.create_text(pad_l, h - 12, anchor="w", text=f"epoch {x_lo}",
                         font=self.F["tiny"], fill=C["muted"])
        self.create_text(w - pad_r, h - 12, anchor="e", text=f"epoch {x_hi}",
                         font=self.F["tiny"], fill=C["muted"])

        # the best validation epoch, which is the one the weights roll back to
        best = min(self.history, key=lambda p: p[2])
        bx = sx(best[0])
        self.create_line(bx, pad_t, bx, h - pad_b, fill=C["faint"], dash=(4, 3))
        self.create_text(bx + 5, h - pad_b - 4, anchor="sw",
                         text=f"best epoch {best[0]}", fill=C["muted"],
                         font=self.F["tiny"])

        for idx, color in ((1, C["train"]), (2, C["val"])):
            pts = []
            for p in self.history:
                pts += [sx(p[0]), sy(p[idx])]
            self.create_line(*pts, fill=color, width=2)

        # legend
        x = pad_l
        for color, label in ((C["train"], "training loss"),
                             (C["val"], "validation loss")):
            self.create_line(x, 13, x + 18, 13, fill=color, width=3)
            t = self.create_text(x + 24, 13, anchor="w", text=label,
                                 font=self.F["small"], fill=C["text"])
            x = self.bbox(t)[2] + 18


# ==========================================================================
# tables
# ==========================================================================

def make_table(parent, columns, F, height=8):
    """
    columns: list of (key, heading, width, anchor). Returns (frame, tree).
    Rows alternate shading; extra tags are configured by the caller.
    """
    frame = tk.Frame(parent, bg=C["panel"], highlightthickness=1,
                     highlightbackground=C["border"])
    tree = ttk.Treeview(frame, columns=[c[0] for c in columns],
                        show="headings", height=height)
    for key, heading, width, anchor in columns:
        tree.heading(key, text=heading, anchor=anchor)
        tree.column(key, width=width, minwidth=40, anchor=anchor,
                    stretch=key == columns[-1][0])
    sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=sb.set)
    tree.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    tree.tag_configure("odd", background=C["stripe"])
    tree.tag_configure("pick", background=C["accent_lt"], font=F["bold"])
    tree.tag_configure("best", background=C["good_lt"], font=F["bold"])
    tree.tag_configure("dim", foreground=C["muted"])
    tree.tag_configure("buy", foreground=C["good"])
    tree.tag_configure("sell", foreground=C["bad"])
    return frame, tree


def fill_table(tree, rows):
    """rows: list of (values, tags)."""
    tree.delete(*tree.get_children())
    for i, (values, tags) in enumerate(rows):
        tags = tuple(tags) + (("odd",) if i % 2 else ())
        tree.insert("", "end", values=values, tags=tags)


# ==========================================================================
# the window
# ==========================================================================

class TraderApp:

    SIDEBAR_W = 330

    def __init__(self, root):
        self.root = root
        root.title("Stock Trader  ·  CS 4200 Class Project")
        root.geometry("1360x880")
        root.minsize(1120, 720)

        self.F = pick_fonts(root)
        setup_style(root, self.F)

        # everything the run produces, held so tabs can read it
        self.prices = None
        self.news = None
        self.feat = None
        self.result = None
        self.settings = None
        self._log_tail = ""

        self._build_status()          # packed first so it sits at the bottom
        self._build_sidebar()
        self._build_main()

        self.log("Load a price file and a news file on the left, check the "
                 "settings, then press Run pipeline.\n"
                 "Every stage prints here as it finishes.\n")

    # ============================================================ sidebar
    def _build_sidebar(self):
        F = self.F
        side = tk.Frame(self.root, bg=C["panel"], highlightthickness=1,
                        highlightbackground=C["border"])
        side.pack(side="left", fill="y")

        # the run button lives outside the scroll area so it is always visible
        foot = tk.Frame(side, bg=C["panel"], padx=16, pady=12)
        foot.pack(side="bottom", fill="x")
        tk.Frame(side, bg=C["border"], height=1).pack(side="bottom", fill="x")

        scroll = ScrollFrame(side, self.SIDEBAR_W)
        scroll.pack(side="top", fill="both", expand=True)
        body = scroll.inner

        head = tk.Frame(body, bg=C["panel"], padx=16, pady=10)
        head.pack(fill="x")
        tk.Label(head, text="Stock Trader", font=F["title"], bg=C["panel"],
                 fg=C["text"]).pack(anchor="w")
        tk.Label(head, text="Predict · read the news · plan the trades",
                 font=F["small"], bg=C["panel"], fg=C["muted"]).pack(anchor="w")

        # --- 1. data
        sec = self._section(body, "1", "Data",
                            "Daily prices, plus headlines for the news step.")
        self.price_path = tk.StringVar(value="")
        self.news_path = tk.StringVar(value="")
        self.price_info = self._file_row(sec, "Load prices…", self.on_load_prices,
                                         "No price file loaded")
        self.news_info = self._file_row(sec, "Load news…", self.on_load_news,
                                        "No news file loaded")

        # --- 2. split
        sec = self._section(body, "2", "Time split",
                            "Train on older data, test on newer. 20 trading "
                            "days are dropped at each boundary.")
        row = self._row(sec)
        self.val_start = self._field(row, "Validation starts", "2024-07-01", "")
        self.test_start = self._field(row, "Test starts", "2025-01-01", "")

        # --- 3. models
        sec = self._section(body, "3", "Models",
                            "The network predicts 20-day returns. The forest "
                            "(Assignment 2) is kept for comparison.")
        row = self._row(sec)
        self.hidden = self._field(row, "Hidden layers", "32, 16",
                                  "")
        self.lr = self._field(row, "Learning rate", "0.001", "")
        row = self._row(sec)
        self.epochs = self._field(row, "Epochs", "200", "")
        self.trees = self._field(row, "Forest trees", "200", "")
        self.depth = self._field(row, "Max depth", "5", "")

        # --- 4. portfolio
        sec = self._section(body, "4", "Portfolio & trading",
                            "How the picks are chosen and what trading costs.")
        row = self._row(sec)
        self.cash = self._field(row, "Cash ($)", "10000", "")
        self.fee = self._field(row, "Fee per trade ($)", "5.00", "")
        row = self._row(sec)
        self.top_n = self._field(row, "Stocks to pick", "5", "")
        self.sent_weight = self._field(row, "Sentiment weight", "0.05",
                                       "0 = ignore news")
        row = self._row(sec)
        self.tolerance = self._field(row, "Share tolerance (%)", "5",
                                     "raise if planning is slow")

        # --- 5. llm
        sec = self._section(body, "5", "Language model",
                            "Gemini scores headlines and writes the explanation.")
        self.use_llm = tk.BooleanVar(value=False)
        ttk.Checkbutton(sec, text="Use the LLM (Gemini)", variable=self.use_llm,
                        style="Panel.TCheckbutton",
                        command=self._update_llm_note).pack(anchor="w")
        self.llm_note = tk.Label(sec, font=F["tiny"], bg=C["panel"],
                                 justify="left", anchor="w",
                                 wraplength=self.SIDEBAR_W - 40)
        self.llm_note.pack(anchor="w", fill="x", pady=(2, 6))
        row = self._row(sec)
        self.max_calls = self._field(row, "Max LLM calls", "300",
                                     "~4 s each on the free tier")
        self._update_llm_note()

        
        # --- run
        self.run_btn = ttk.Button(foot, text="▶  Run pipeline",
                                  style="Accent.TButton", command=self.on_run)
        self.run_btn.pack(fill="x")
        self.ready_note = tk.Label(foot, text="Load a price file to start.",
                                   font=F["tiny"], bg=C["panel"], fg=C["muted"])
        self.ready_note.pack(anchor="w", pady=(6, 0))

    def _section(self, parent, num, title, hint):
        F = self.F
        tk.Frame(parent, bg=C["border"], height=1).pack(fill="x")
        sec = tk.Frame(parent, bg=C["panel"], padx=16, pady=9)
        sec.pack(fill="x")
        top = tk.Frame(sec, bg=C["panel"])
        top.pack(fill="x")
        tk.Label(top, text=num, font=F["tiny"], bg=C["accent"], fg="#ffffff",
                 width=2).pack(side="left")
        tk.Label(top, text=title, font=F["h2"], bg=C["panel"],
                 fg=C["text"]).pack(side="left", padx=(8, 0))
        tk.Label(sec, text=hint, font=F["tiny"], bg=C["panel"], fg=C["muted"],
                 justify="left", anchor="w",
                 wraplength=self.SIDEBAR_W - 40).pack(fill="x", pady=(3, 6))
        return sec

    def _row(self, parent):
        row = tk.Frame(parent, bg=C["panel"])
        row.pack(fill="x", pady=(0, 6))
        return row

    def _field(self, row, label, default, hint):
        """Label, entry, and a grey hint under it. Returns the StringVar."""
        F = self.F
        cell = tk.Frame(row, bg=C["panel"])
        cell.pack(side="left", fill="x", expand=True, padx=(0, 8))
        tk.Label(cell, text=label, font=F["small"], bg=C["panel"],
                 fg=C["text"]).pack(anchor="w")
        var = tk.StringVar(value=default)
        ttk.Entry(cell, textvariable=var, width=8, font=F["ui"])\
            .pack(fill="x", pady=(2, 0))
        if hint:
            tk.Label(cell, text=hint, font=F["tiny"], bg=C["panel"],
                     fg=C["faint"], justify="left", anchor="w",
                     wraplength=self.SIDEBAR_W - 40).pack(anchor="w", fill="x")
        return var

    def _file_row(self, parent, button, command, empty):
        F = self.F
        row = tk.Frame(parent, bg=C["panel"])
        row.pack(fill="x", pady=(0, 8))
        ttk.Button(row, text=button, command=command).pack(anchor="w")
        info = tk.Label(row, text=empty, font=F["tiny"], bg=C["panel"],
                        fg=C["faint"], justify="left", anchor="w",
                        wraplength=self.SIDEBAR_W - 40)
        info.pack(anchor="w", fill="x", pady=(3, 0))
        return info

    def _update_llm_note(self):
        has_key = llm_client.get_key() is not None
        cache = os.path.exists("sentiment_cache.json")
        if not self.use_llm.get():
            text = ("Offline mode. " + ("Cached sentiment scores will be used."
                                        if cache else
                                        "No cache found, so sentiment is 0.0."))
            color = C["muted"]
        elif has_key:
            text, color = "✓ GEMINI_API_KEY found. Live calls are on.", C["good"]
        else:
            text = ("✗ GEMINI_API_KEY is not set, so this runs offline. "
                    "Set it in the terminal before launching.")
            color = C["warn"]
        self.llm_note.configure(text=text, fg=color)

    # ======================================================= main area
    def _build_main(self):
        F = self.F
        main = tk.Frame(self.root, bg=C["bg"], padx=18, pady=14)
        main.pack(side="left", fill="both", expand=True)

        # header: the stage tracker
        tk.Label(main, text="Pipeline", font=F["tiny"], bg=C["bg"],
                 fg=C["muted"]).pack(anchor="w")
        self.tracker = StageTracker(main, F, on_click=lambda t: self.nb.select(t))
        self.tracker.pack(anchor="w", pady=(4, 12))

        # summary cards
        cards = tk.Frame(main, bg=C["bg"])
        cards.pack(fill="x", pady=(0, 12))
        self.card_date = StatCard(cards, F, "Decision date")
        self.card_model = StatCard(cards, F, "Network test accuracy")
        self.card_port = StatCard(cards, F, "Portfolio")
        self.card_plan = StatCard(cards, F, "Trade plan")
        for i, c in enumerate((self.card_date, self.card_model,
                               self.card_port, self.card_plan)):
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            cards.columnconfigure(i, weight=1, uniform="cards")
        self._reset_cards()

        # tabs
        self.nb = ttk.Notebook(main)
        self.nb.pack(fill="both", expand=True)
        self._tab_log()
        self._tab_model()
        self._tab_predictions()
        self._tab_portfolio()
        self._tab_explain()

    def _tab(self, title):
        t = tk.Frame(self.nb, bg=C["panel"], padx=16, pady=14)
        self.nb.add(t, text=title)
        return t

    def _heading(self, parent, text, sub=None):
        F = self.F
        tk.Label(parent, text=text, font=F["h2"], bg=C["panel"],
                 fg=C["text"]).pack(anchor="w")
        if sub:
            tk.Label(parent, text=sub, font=F["small"], bg=C["panel"],
                     fg=C["muted"], justify="left", anchor="w",
                     wraplength=900).pack(anchor="w", fill="x", pady=(2, 8))

    def _textbox(self, parent, font, height, **kw):
        frame = tk.Frame(parent, bg=C["panel"], highlightthickness=1,
                         highlightbackground=C["border"])
        box = tk.Text(frame, wrap="word", font=font, height=height, bd=0,
                      padx=12, pady=10, bg=C["panel"], fg=C["text"],
                      highlightthickness=0, insertbackground=C["text"], **kw)
        sb = ttk.Scrollbar(frame, orient="vertical", command=box.yview)
        box.configure(yscrollcommand=sb.set)
        box.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        return frame, box

    # --- tab 1: log
    def _tab_log(self):
        t = self._tab("Run log")
        self._heading(t, "Everything the pipeline did, stage by stage",
                      "Date ranges, the embargo, the scaler statistics, "
                      "training progress and each result, in the order "
                      "they happen.")
        frame, self.logbox = self._textbox(t, self.F["mono"], 20)
        self.logbox.configure(bg="#fbfcfd")
        self.logbox.tag_configure("stage", foreground=C["accent"],
                                  font=self.F["bold"], spacing1=8)
        self.logbox.tag_configure("warn", foreground=C["bad"])
        frame.pack(fill="both", expand=True)

    # --- tab 2: model
    def _tab_model(self):
        t = self._tab("Model")
        self._heading(t, "Training loss",
                      "Lower is better. If validation loss (orange) starts "
                      "rising while training loss keeps falling, the network "
                      "is memorising. The weights are rolled back to the "
                      "dashed line.")
        wrap = tk.Frame(t, bg=C["panel"], highlightthickness=1,
                        highlightbackground=C["border"])
        wrap.pack(fill="x", pady=(0, 14))
        self.loss_canvas = LossCanvas(wrap, self.F)
        self.loss_canvas.pack(fill="x")

        self._heading(t, "Model comparison on the test set",
                      "Direction accuracy is how often the model gets "
                      "up vs down right. Honest results on stock data land "
                      "around 52–55%; anything over 80% means data leaked "
                      "from the future. Rank correlation: does it order the "
                      "stocks correctly (above 0 is useful).")
        frame, self.cmp_tree = make_table(t, [
            ("model", "Model", 420, "w"),
            ("direction", "Direction accuracy", 160, "center"),
            ("rank_corr", "Rank correlation", 150, "center"),
            ("rmse", "Error (RMSE)", 130, "center"),
            ("note", "", 120, "w"),
        ], self.F, height=5)
        frame.pack(fill="x")
        self.verdict = Callout(t, self.F)
        self.verdict.pack(fill="x", pady=(10, 0))

    # --- tab 3: predictions
    def _tab_predictions(self):
        t = self._tab("Predictions & sentiment")
        self.pred_heading = tk.StringVar(value="Every stock on the decision day")
        tk.Label(t, textvariable=self.pred_heading, font=self.F["h2"],
                 bg=C["panel"], fg=C["text"]).pack(anchor="w")
        tk.Label(t, font=self.F["small"], bg=C["panel"], fg=C["muted"],
                 justify="left", anchor="w", wraplength=900,
                 text="Predicted return comes from the network. Sentiment "
                      "(−1 to +1) comes from the LLM reading headlines "
                      "published before this date. Final score = predicted "
                      "return + sentiment weight × sentiment. Highlighted "
                      "rows are the stocks that were bought.")\
            .pack(anchor="w", fill="x", pady=(2, 8))
        frame, self.pred_tree = make_table(t, [
            ("rank", "#", 44, "center"),
            ("pick", "Picked", 70, "center"),
            ("ticker", "Stock", 80, "w"),
            ("price", "Price", 100, "e"),
            ("pred", "Predicted 20-day return", 190, "e"),
            ("sent", "News sentiment", 140, "e"),
            ("score", "Final score", 120, "e"),
            ("reason", "Why (from the headlines)", 320, "w"),
        ], self.F, height=14)
        frame.pack(fill="both", expand=True)

    # --- tab 4: portfolio and trades
    def _tab_portfolio(self):
        t = self._tab("Portfolio & trades")
        self._heading(t, "Goal portfolio",
                      "Cash is split equally across the top picks, in whole "
                      "shares.")
        frame, self.port_tree = make_table(t, [
            ("ticker", "Stock", 90, "w"),
            ("shares", "Shares", 90, "e"),
            ("price", "Price", 110, "e"),
            ("dollars", "Cost", 130, "e"),
            ("weight", "Share of portfolio", 160, "e"),
            ("pred", "Predicted return", 150, "e"),
            ("sent", "Sentiment", 120, "e"),
        ], self.F, height=6)
        frame.pack(fill="x")
        self.port_note = tk.Label(t, text="", font=self.F["small"],
                                  bg=C["panel"], fg=C["muted"])
        self.port_note.pack(anchor="w", pady=(6, 14))

        self._heading(t, "Planned trade sequence",
                      "The cheapest order of buys and sells that reaches the "
                      "goal, found with the Assignment 1 A* search. Trades "
                      "come in lots of 1, 10 or 100 shares and each one "
                      "costs the flat fee.")
        self.plan_summary = Callout(t, self.F)
        self.plan_summary.pack(fill="x", pady=(0, 8))
        frame, self.plan_tree = make_table(t, [
            ("step", "Step", 60, "center"),
            ("trade", "Trade", 170, "w"),
            ("cash", "Cash after", 130, "e"),
            ("holdings", "Holdings after", 520, "w"),
        ], self.F, height=10)
        frame.pack(fill="both", expand=True)

    # --- tab 5: explanation
    def _tab_explain(self):
        t = self._tab("Explanation")
        self._heading(t, "The plan in plain English")
        frame, self.explain_box = self._textbox(t, self.F["para"], 7,
                                                spacing2=4)
        frame.pack(fill="both", expand=True, pady=(4, 14))
        self.explain_box.tag_configure("check", foreground=C["bad"],
                                       font=self.F["bold"])

        self._heading(t, "The exact prompt that was sent",
                      "Every number in the paragraph above must appear here "
                      "first. The LLM only writes words; all the numbers "
                      "come from the program. If a number shows up that is "
                      "not in this prompt, it is flagged in red above.")
        frame, self.prompt_box = self._textbox(t, self.F["mono_s"], 10)
        self.prompt_box.configure(bg="#fbfcfd")
        frame.pack(fill="both", expand=True)

    # ============================================================ status
    def _build_status(self):
        bar = tk.Frame(self.root, bg=C["panel"], highlightthickness=1,
                       highlightbackground=C["border"])
        bar.pack(side="bottom", fill="x")
        self.status = tk.StringVar(value="Ready.")
        tk.Label(bar, textvariable=self.status, font=self.F["small"],
                 bg=C["panel"], fg=C["muted"], anchor="w", padx=12, pady=5)\
            .pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(bar, length=220, mode="determinate",
                                        maximum=len(StageTracker.STAGES))
        self.progress.pack(side="right", padx=12)

    # =========================================================== helpers
    def log(self, text):
        # stage headers get coloured; the tracker follows them
        buf = self._log_tail + text
        lines = buf.split("\n")
        self._log_tail = lines.pop()
        for line in lines:
            m = re.match(r"\s*=== Stage (\w+):", line)
            tag = ()
            if m:
                tag = ("stage",)
                idx = self.tracker.start(m.group(1))
                self.progress["value"] = idx
            elif line.strip().startswith("!!") or line.startswith("ERROR"):
                tag = ("warn",)
            self.logbox.insert("end", line.strip("= ") if m else line, tag)
            self.logbox.insert("end", "\n")
        self.logbox.see("end")

    def clear_log(self):
        self.logbox.delete("1.0", "end")
        self._log_tail = ""

    def set_status(self, text):
        self.status.set(text)

    def _reset_cards(self):
        self.card_date.set("—", "set when the run finishes")
        self.card_model.set("—", "direction accuracy vs baseline")
        self.card_port.set("—", "stocks picked and cash invested")
        self.card_plan.set("—", "trades needed and fees")

    def _ready_text(self):
        if self.prices is None:
            return "Load a price file to start."
        if self.news is None:
            return "Prices loaded. A news file is needed for sentiment."
        return "Ready to run."

    # ============================================================ loading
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
            self.price_info.configure(
                fg=C["good"],
                text=f"✓ {os.path.basename(path)}\n"
                     f"{info['n_stocks']} stocks · {info['n_rows']:,} rows · "
                     f"{info['start']} → {info['end']}")
            self.log(f"\nLoaded prices from {path}\n"
                     f"  stocks:     {info['n_stocks']}\n"
                     f"  rows:       {info['n_rows']:,}\n"
                     f"  date range: {info['start']} to {info['end']}\n")
            self.tracker.reset(loaded=True)
            self.set_status("Price file loaded.")
        except Exception as e:
            messagebox.showerror("Load failed", str(e))
            self.set_status("Price load failed.")
        self.ready_note.configure(text=self._ready_text())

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
            self.news_info.configure(
                fg=C["good"],
                text=f"✓ {os.path.basename(path)}\n"
                     f"{info['n_headlines']:,} headlines · "
                     f"{info['n_stocks']} stocks · "
                     f"{info['start']} → {info['end']}")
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
        self.ready_note.configure(text=self._ready_text())

    # ================================================================ run
    def read_settings(self):
        """Pull every box, check it, and hand back one dict."""
        import pandas as pd

        def num(var, cast, name):
            try:
                return cast(var.get().strip())
            except ValueError:
                raise ValueError(f"{name} has to be a number, "
                                 f"got '{var.get()}'.") from None

        try:
            hidden = tuple(int(x.strip()) for x in self.hidden.get().split(",")
                           if x.strip())
        except ValueError:
            hidden = ()
        if not hidden or any(h < 1 for h in hidden):
            raise ValueError("Hidden layers must be positive whole numbers "
                             "separated by commas, like: 32, 16")

        s = {
            "val_start": self.val_start.get().strip(),
            "test_start": self.test_start.get().strip(),
            "hidden": hidden,
            "lr": num(self.lr, float, "Learning rate"),
            "epochs": num(self.epochs, int, "Epochs"),
            "trees": num(self.trees, int, "Forest trees"),
            "depth": num(self.depth, int, "Max depth"),
            "sent_weight": num(self.sent_weight, float, "Sentiment weight"),
            "top_n": num(self.top_n, int, "Stocks to pick"),
            "cash": num(self.cash, float, "Cash"),
            "fee": num(self.fee, float, "Fee per trade"),
            "tolerance": num(self.tolerance, float, "Share tolerance"),
            "max_calls": num(self.max_calls, int, "Max LLM calls"),
            "use_llm": bool(self.use_llm.get()),
        }
        for key, name in (("val_start", "Validation start"),
                          ("test_start", "Test start")):
            try:
                pd.to_datetime(s[key])
            except (ValueError, TypeError):
                raise ValueError(f"{name} must be a date like 2025-01-01.") \
                    from None
        if pd.to_datetime(s["val_start"]) >= pd.to_datetime(s["test_start"]):
            raise ValueError("Validation has to start before the test period.")

        if s["lr"] <= 0 or s["epochs"] < 1:
            raise ValueError("Learning rate must be above 0 and epochs at least 1.")
        if s["top_n"] < 1 or s["cash"] <= 0 or s["fee"] < 0:
            raise ValueError("Stocks to pick and cash must be positive, and "
                             "the fee cannot be negative.")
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
            messagebox.showerror("Check the settings", str(e))
            return

        self.settings = settings
        self.run_btn.configure(state="disabled", text="Running…")
        self.clear_log()
        self.loss_canvas.reset()
        self.tracker.reset(loaded=True)
        self.progress["value"] = 0
        self._reset_cards()
        for tree in (self.cmp_tree, self.pred_tree, self.port_tree,
                     self.plan_tree):
            tree.delete(*tree.get_children())
        self.verdict.set("", "info")
        self.plan_summary.set("", "info")
        self.port_note.configure(text="")
        self.explain_box.delete("1.0", "end")
        self.prompt_box.delete("1.0", "end")
        self.nb.select(0)
        self.set_status("Running…")

        t = threading.Thread(target=self._worker, args=(settings,), daemon=True)
        t.start()

    # The nine stages live in pipeline.py. This class only supplies the
    # hooks, and every one of them bounces back onto the UI thread with
    # root.after, because Tkinter widgets cannot be touched from a worker.

    def _worker(self, settings):
        ok = False
        try:
            result = pipeline.run(self.prices, self.news, settings,
                                  hooks=UiHooks(self), feat=self.feat)
            self.feat = result["feat_base"]
            self.result = result
            ok = True
        except Exception as e:
            tb = traceback.format_exc()
            self.ui(self._show_error, str(e), tb)
        finally:
            self.ui(self._run_finished, ok)

    def ui(self, fn, *args):
        """Anything that touches a widget has to go back to the UI thread."""
        self.root.after(0, fn, *args)

    def _run_finished(self, ok):
        self.run_btn.configure(state="normal", text="▶  Run pipeline")
        if ok:
            self.tracker.finish_all()
            self.progress["value"] = len(StageTracker.STAGES)
            self.set_status("Done. Click a step in the pipeline bar or a tab "
                            "to see its results.")

    # ======================================================== UI updaters
    def _push_loss(self, epoch, train_loss, val_loss):
        self.loss_canvas.push(epoch, train_loss, val_loss)
        # redrawing every epoch would make the window crawl, so every fifth
        if epoch % 5 == 0:
            self.loss_canvas.redraw()

    def _show_comparison(self, rows, verdict):
        self.loss_canvas.redraw()
        base = rows[0]["direction"] if rows else 0
        best = max(rows[1:], key=lambda r: r["direction"]) if len(rows) > 1 else None
        out = []
        for i, r in enumerate(rows):
            if i == 0:
                note, tags = "baseline", ("dim",)
            else:
                d = (r["direction"] - base) * 100
                note = f"{d:+.1f} pts vs base"
                tags = ("best",) if r is best and d > 0 else ()
            out.append(((r["model"], f"{r['direction'] * 100:.1f}%",
                         f"{r['rank_corr']:+.3f}", f"{r['rmse']:.4f}", note),
                        tags))
        fill_table(self.cmp_tree, out)

        v = verdict.lower()
        kind = ("bad" if "too good" in v else
                "warn" if ("nothing beat" in v or "noise" in v) else "good")
        self.verdict.set(verdict, kind)

        if rows:
            net = rows[-1]
            gap = (net["direction"] - base) * 100
            self.card_model.set(
                f"{net['direction'] * 100:.1f}%",
                f"{gap:+.1f} pts vs {base * 100:.1f}% baseline",
                C["good"] if gap > 1 else (C["warn"] if gap > -1 else C["bad"]))

    def _show_predictions(self, ranked, reasons, date_str):
        top_n = (self.settings or {}).get("top_n", 0)
        self.pred_heading.set(f"Every stock on the decision day, {date_str}")
        self.card_date.set(date_str, "last day of the test period")
        rows = []
        for i, (_, r) in enumerate(ranked.iterrows(), 1):
            picked = i <= top_n
            rows.append(((
                i, "✓" if picked else "", r["ticker"], f"${r['price']:,.2f}",
                f"{arrow(r['pred_return'])} {pct(r['pred_return'])}",
                f"{arrow(r['sentiment'])} {r['sentiment']:+.2f}",
                f"{r['score']:+.4f}",
                reasons.get((r["ticker"], date_str), "")),
                ("pick",) if picked else ()))
        fill_table(self.pred_tree, rows)

    def _show_portfolio(self, portfolio):
        rows = []
        for _, r in portfolio.iterrows():
            rows.append(((r["ticker"], int(r["shares"]), f"${r['price']:,.2f}",
                          f"${r['dollars']:,.2f}", f"{r['weight'] * 100:.1f}%",
                          f"{arrow(r['pred_return'])} {pct(r['pred_return'])}",
                          f"{arrow(r['sentiment'])} {r['sentiment']:+.2f}"),
                         ()))
        fill_table(self.port_tree, rows)

        cash = (self.settings or {}).get("cash", 0.0)
        spent = float(portfolio["dollars"].sum()) if len(portfolio) else 0.0
        self.port_note.configure(
            text=f"Invested ${spent:,.2f} of ${cash:,.2f}  ·  "
                 f"${cash - spent:,.2f} left as cash (whole shares only)")
        names = ", ".join(portfolio["ticker"]) if len(portfolio) else "none"
        self.card_port.set(f"{len(portfolio)} stocks",
                           f"${spent:,.0f} invested: {names}")

    def _show_plan(self, plan_rows, summary, total_fee):
        rows = []
        for r in plan_rows:
            trade = r["trade"] or "(starting position)"
            tags = (("buy",) if trade.upper().startswith("BUY") else
                    ("sell",) if trade.upper().startswith("SELL") else ("dim",))
            rows.append(((r["step"], trade, r["cash_after"],
                          r["holdings_after"]), tags))
        fill_table(self.plan_tree, rows)

        if summary.get("note"):
            self.plan_summary.set(summary["note"],
                                  "good" if summary.get("goal_reached") else "bad")
            self.card_plan.set("—", summary["note"][:60],
                               None if summary.get("goal_reached") else C["bad"])
            return
        self.plan_summary.set(
            f"{summary['trades']} trades, ${total_fee:,.2f} in fees.  "
            f"{summary['algorithm']} expanded {summary['expanded']:,} search "
            f"nodes in {summary['seconds']:.2f}s with a "
            f"{summary['tolerance_pct']:g}% share tolerance.  "
            + ("Goal reached." if summary["goal_reached"] else
               "Goal NOT reached."),
            "good" if summary["goal_reached"] else "bad")
        self.card_plan.set(f"{summary['trades']} trades",
                           f"${total_fee:,.2f} in fees")

    def _show_explanation(self, paragraph, prompt):
        self.explain_box.delete("1.0", "end")
        body, sep, check = paragraph.partition("\n\n[Check:")
        self.explain_box.insert("1.0", body)
        if sep:
            self.explain_box.insert("end", "\n\n[Check:" + check, ("check",))
        self.prompt_box.delete("1.0", "end")
        self.prompt_box.insert("1.0", prompt)

    def _show_error(self, msg, tb):
        self.set_status("Error during run. See the run log for details.")
        self.log("\nERROR: " + msg + "\n\n" + tb + "\n")
        self.nb.select(0)
        messagebox.showerror("Run failed", msg)


class UiHooks(pipeline.Hooks):
    """
    Bridges the pipeline to the window. Nothing in here does any work,
    it only forwards. Swap this for pipeline.PrintHooks and the same run
    goes to a terminal with no display at all.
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
    TraderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
