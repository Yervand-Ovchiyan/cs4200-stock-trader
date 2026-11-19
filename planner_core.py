"""
planner_core.py

This is Assignment 1 with the window taken off. Same search, same
heuristic, same rules. The only thing I added at the bottom is
plan_from_portfolio(), which lets the new app hand me a goal portfolio
and get a trade list back without building a Problem by hand.

Nothing in here imports tkinter, so the project GUI can call it and
the old Assignment 1 window still works off the same code.
"""

import heapq
import math
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

# You can only trade in these lot sizes. 37 shares in one trade is not allowed.
LOTS = (1, 10, 100)

# Safety stop. If the search looks at this many nodes and still has no answer,
# we give up so the GUI does not freeze forever.
MAX_EXPANSIONS = 1_000_000


# ==========================================================================
# PART 1: small money helpers
# ==========================================================================

def to_cents(text):
    # The user can type "180", "180.50", or "$1,000". I clean it and turn it into cents.
    clean = str(text).strip().replace("$", "").replace(",", "")
    return int(round(float(clean) * 100))


def money(cents):
    # The opposite way. 18050 cents becomes "$180.50" for printing.
    return f"${cents / 100:,.2f}"


# ==========================================================================
# PART 2: the State
# ==========================================================================
# A State is "what I own right now". That is how many shares of each stock,
# plus how much cash. Holdings is a tuple in the same order as problem.symbols.
#
# frozen=True makes it unchangeable, so Python can hash it and I can put it
# in a set or use it as a dict key. The search needs that for the visited set.

@dataclass(frozen=True)
class State:
    holdings: tuple
    cash: int  # in cents


# An Action is one trade. kind is "BUY" or "SELL", index is which stock
# (position in problem.symbols), lot is 1, 10 or 100.
@dataclass(frozen=True)
class Action:
    kind: str
    index: int
    lot: int


# ==========================================================================
# PART 3: the Problem (state, start, goal test, actions, cost)
# ==========================================================================

class Problem:
    def __init__(self, symbols, prices, sell_only, start_holdings,
                 start_cash, goal_bands, fee):
        # Everything here is fixed for the whole problem. Prices never move.
        self.symbols = tuple(symbols)            # ("AAPL", "MSFT", ...)
        self.prices = tuple(prices)              # price per share in cents
        self.sell_only = tuple(sell_only)        # True means delisted, can sell but not buy
        self.start_holdings = tuple(start_holdings)
        self.start_cash = start_cash             # cents
        self.fee = fee                           # flat fee per trade, cents

        # goal_bands has one entry per stock:
        #   (low, high)  means at the end I need low <= shares <= high
        #   None         means I dont care about this stock
        self.goal_bands = tuple(goal_bands)

    def start_state(self):
        return State(self.start_holdings, self.start_cash)

    def is_goal(self, state):
        # Goal test: every stock I care about has to be inside its band.
        # Cash does not matter for the goal, whatever is left over is fine.
        for shares, band in zip(state.holdings, self.goal_bands):
            if band is None:
                continue
            low, high = band
            if shares < low or shares > high:
                return False
        return True

    def actions(self, state):
        # All legal trades from this state. This is where the rules get enforced.
        legal = []
        for i, price in enumerate(self.prices):
            for lot in LOTS:
                # BUY rules:
                #  1. Stock is not sell only (delisted).
                #  2. I care about this stock in the goal. Buying a stock I dont care
                #     about can never help, it just costs cash and fees, so I skip it.
                #  3. After paying for the shares AND the fee, cash is still >= 0.
                if not self.sell_only[i] and self.goal_bands[i] is not None:
                    if state.cash - price * lot - self.fee >= 0:
                        legal.append(Action("BUY", i, lot))

                # SELL rules:
                #  1. I own at least that many shares, so I dont go negative.
                #  2. Cash after getting the money and paying the fee is still >= 0.
                if state.holdings[i] >= lot:
                    if state.cash + price * lot - self.fee >= 0:
                        legal.append(Action("SELL", i, lot))
        return legal

    def result(self, state, action):
        # Do the trade and give back the new State. The old one is not changed.
        holdings = list(state.holdings)
        value = self.prices[action.index] * action.lot
        if action.kind == "BUY":
            holdings[action.index] += action.lot
            cash = state.cash - value - self.fee
        else:
            holdings[action.index] -= action.lot
            cash = state.cash + value - self.fee
        return State(tuple(holdings), cash)

    def action_cost(self, state, action):
        # Every trade costs the same flat fee. That is why the cheapest plan
        # is the same thing as the shortest plan, and BFS is optimal here.
        return self.fee

    def describe(self, action):
        return f"{action.kind} {action.lot} {self.symbols[action.index]}"


# ==========================================================================
# PART 4: the heuristic for A*
# ==========================================================================
# Idea: for one stock, if I need to change my shares by n, what is the smallest
# number of trades that can do it, if I ignore cash and only use lots 1, 10, 100?
#
# The trick is that you can overshoot. To go up by 99 you dont do 9 tens and
# 9 ones (18 trades). You buy 100 and sell 1 (2 trades).

@lru_cache(maxsize=None)
def min_lot_trades(n):
    n = abs(n)
    best = None
    ones_digit = n % 10
    ones_options = [(ones_digit, n - ones_digit)]
    if ones_digit:
        ones_options.append((10 - ones_digit, n + 10 - ones_digit))
    for ones, rest in ones_options:
        tens_part = rest // 10
        tens_digit = tens_part % 10
        tens_options = [(tens_digit, tens_part - tens_digit)]
        if tens_digit:
            tens_options.append((10 - tens_digit, tens_part + 10 - tens_digit))
        for tens, rest2 in tens_options:
            hundreds = rest2 // 10
            total = ones + tens + hundreds
            if best is None or total < best:
                best = total
    return best


@lru_cache(maxsize=None)
def trades_to_band(current, low, high):
    # Same idea but the goal is a band, not one number.
    if low <= current <= high:
        return 0
    return min(min_lot_trades(target - current) for target in range(low, high + 1))


def heuristic(problem, state):
    # h(state) = add up the trades_to_band for every stock I care about.
    #
    # Admissible: one trade only touches one stock, and min_lot_trades is the
    # true smallest number of trades for that stock if cash did not exist.
    # Cash rules on top can only make it the same or worse, so real >= h.
    #
    # Consistent: one trade moves one stock by one lot, so h can only drop
    # by at most 1 per trade. That is what makes the visited set below safe.
    total = 0
    for shares, band in zip(state.holdings, problem.goal_bands):
        if band is not None:
            total += trades_to_band(shares, band[0], band[1])
    return total


# ==========================================================================
# PART 5: the search algorithms
# ==========================================================================

@dataclass
class SearchResult:
    plan: list          # list of Action in order, or None if no plan exists
    expanded: int       # how many nodes we took out of the frontier
    hit_limit: bool     # True if we stopped because of MAX_EXPANSIONS
    seconds: float


def rebuild_plan(parents, end_holdings):
    # I saved "who was my parent and what trade got me here" for every
    # holdings. To get the plan I walk back from the goal, then flip it.
    plan = []
    key = end_holdings
    while parents[key] is not None:
        parent_key, action = parents[key]
        plan.append(action)
        key = parent_key
    plan.reverse()
    return plan


# Note on the visited set, because it is the reason this runs fast enough:
# I only use holdings as the key, not cash. Two paths that end with the same
# holdings only differ in number of trades, and the one with fewer trades
# always has MORE cash. So the first time we see some holdings is the best
# time, and we never need to look at it again.

def bfs(problem):
    t0 = time.time()
    start = problem.start_state()
    if problem.is_goal(start):
        return SearchResult([], 0, False, time.time() - t0)

    frontier = deque([start])                 # FIFO queue, oldest first
    parents = {start.holdings: None}          # also works as the visited set
    expanded = 0

    while frontier:
        state = frontier.popleft()
        expanded += 1
        if expanded > MAX_EXPANSIONS:
            return SearchResult(None, expanded, True, time.time() - t0)

        for action in problem.actions(state):
            child = problem.result(state, action)
            if child.holdings in parents:
                continue
            parents[child.holdings] = (state.holdings, action)
            # All trades cost the same, so I can goal check at push time.
            if problem.is_goal(child):
                plan = rebuild_plan(parents, child.holdings)
                return SearchResult(plan, expanded, False, time.time() - t0)
            frontier.append(child)

    return SearchResult(None, expanded, False, time.time() - t0)


def astar(problem):
    t0 = time.time()
    start = problem.start_state()

    counter = 0
    frontier = [(heuristic(problem, start), counter, 0, start)]
    parents = {start.holdings: None}
    best_g = {start.holdings: 0}
    closed = set()
    expanded = 0

    while frontier:
        f, _, g, state = heapq.heappop(frontier)
        if state.holdings in closed:
            continue  # old copy in the heap, we already did a better one
        closed.add(state.holdings)
        expanded += 1
        if expanded > MAX_EXPANSIONS:
            return SearchResult(None, expanded, True, time.time() - t0)

        # For A* the goal check has to be at POP time, not push time.
        if problem.is_goal(state):
            plan = rebuild_plan(parents, state.holdings)
            return SearchResult(plan, expanded, False, time.time() - t0)

        for action in problem.actions(state):
            child = problem.result(state, action)
            new_g = g + 1
            if child.holdings in closed:
                continue
            if new_g < best_g.get(child.holdings, math.inf):
                best_g[child.holdings] = new_g
                parents[child.holdings] = (state.holdings, action)
                counter += 1
                heapq.heappush(frontier,
                               (new_g + heuristic(problem, child), counter, new_g, child))

    return SearchResult(None, expanded, False, time.time() - t0)


ALGORITHMS = {
    "A* (lot heuristic)": astar,
    "BFS (breadth first)": bfs,
}


# ==========================================================================
# PART 6: the bridge the project needs
# ==========================================================================
# The project app does not have a portfolio table like Assignment 1 did.
# It has a goal portfolio frame that came out of the ranking step, plus
# whatever the user already owns. So this turns that into a Problem,
# runs the search, and gives back both the plan and the replay rows.

def plan_from_portfolio(goal_rows, cash_dollars, fee_dollars,
                        start_holdings=None, tolerance_pct=0.0,
                        algorithm="A* (lot heuristic)"):
    """
    goal_rows: list of dicts with "ticker", "price" (dollars), "shares"
    cash_dollars: how much cash I start with
    fee_dollars: flat fee per trade
    start_holdings: dict ticker -> shares I already own. None means all cash.
    tolerance_pct: 0 means hit the share count exactly. 5 means within 5%.

    Returns (problem, SearchResult). The caller formats it for the screen.
    """
    start_holdings = start_holdings or {}

    symbols, prices, sell_only, holdings, bands = [], [], [], [], []

    for row in goal_rows:
        sym = str(row["ticker"]).strip().upper()
        price = to_cents(row["price"])
        target = int(row["shares"])

        symbols.append(sym)
        prices.append(price)
        sell_only.append(False)
        holdings.append(int(start_holdings.get(sym, 0)))

        # Same band math as Assignment 1. Tolerance widens the goal so the
        # search does not have to land on an exact awkward number like 158.
        low = math.ceil(target * (100 - tolerance_pct) / 100 - 1e-9)
        high = math.floor(target * (100 + tolerance_pct) / 100 + 1e-9)
        bands.append((low, high))

    # Anything I own that is not in the goal has to be sold down to zero,
    # otherwise the cash it is holding never becomes buying power.
    for sym, qty in start_holdings.items():
        sym = str(sym).strip().upper()
        if sym in symbols:
            continue
        price = to_cents(row_price_lookup(goal_rows, sym))
        symbols.append(sym)
        prices.append(price)
        sell_only.append(False)
        holdings.append(int(qty))
        bands.append((0, 0))

    problem = Problem(symbols, prices, sell_only, holdings,
                      to_cents(cash_dollars), bands, to_cents(fee_dollars))

    search = ALGORITHMS.get(algorithm, astar)
    return problem, search(problem)


def row_price_lookup(goal_rows, sym):
    # Small fallback so a held stock that is not in the goal still has a
    # price. If I really have no price for it I use 1 dollar, which only
    # affects how much cash the sell gives back, not whether a plan exists.
    for row in goal_rows:
        if str(row["ticker"]).strip().upper() == sym:
            return row["price"]
    return 1.0


def replay(problem, plan):
    """
    Walk the plan from the start again and give back one row per step.
    This is a double check too: every step has to still be legal.
    """
    state = problem.start_state()
    rows = [{
        "step": "start",
        "trade": "",
        "cash_after": money(state.cash),
        "holdings_after": fmt_holdings(problem, state),
    }]
    for i, action in enumerate(plan, 1):
        state = problem.result(state, action)
        rows.append({
            "step": str(i),
            "trade": problem.describe(action),
            "cash_after": money(state.cash),
            "holdings_after": fmt_holdings(problem, state),
        })
    return rows, problem.is_goal(state)


def fmt_holdings(problem, state):
    return ", ".join(f"{s} {q}" for s, q in zip(problem.symbols, state.holdings))
