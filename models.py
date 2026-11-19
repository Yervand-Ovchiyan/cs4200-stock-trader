"""
models.py

The three things that go in the comparison table, plus the metrics they
all get scored with. My half of the project ends here.

The label is a return now, not up/down, so every model in here predicts
a number. But the walkthrough still reports DIRECTION ACCURACY as the
headline metric, because that is the column you can compare straight
back to Assignment 2. So each model gets scored three ways:

    rmse        how far off the predicted return was, on average
    direction   did I at least get the sign right
    rank_corr   if I sort stocks by my prediction, is that order any good

rank_corr is the one that actually matters for this app, because I am
not spending the predicted number, I am using it to rank stocks and
pick the top N. A model can have bad RMSE and still rank fine.

The honest range from the walkthrough is about 52 to 55 percent
direction accuracy. If anything in here goes over 80, or rank_corr
comes back near 1, that is a bug and not a discovery. Work down the
four leak checks in trader_core before believing it.
"""

import copy
import warnings

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor


# ==========================================================================
# metrics
# ==========================================================================

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def direction_accuracy(y_true, y_pred):
    """
    Fraction of the time the sign matched. A predicted return of exactly
    zero counts as "not up", same as a label of exactly zero, so the two
    sides are treated the same way.
    """
    t = np.asarray(y_true) > 0
    p = np.asarray(y_pred) > 0
    return float(np.mean(t == p))


def rank_correlation(y_true, y_pred):
    """
    Spearman. Did I put the stocks in roughly the right order. Returns
    0.0 if every prediction is identical, because then there is no order
    to score and scipy hands back nan.
    """
    if np.allclose(np.asarray(y_pred), np.asarray(y_pred)[0]):
        return 0.0
    rho, _ = spearmanr(y_true, y_pred)
    return 0.0 if np.isnan(rho) else float(rho)


def score_all(y_true, y_pred):
    """One dict per model, which is one row of the comparison table."""
    return {
        "rmse": rmse(y_true, y_pred),
        "direction": direction_accuracy(y_true, y_pred),
        "rank_corr": rank_correlation(y_true, y_pred),
    }


# ==========================================================================
# model 1: the baseline
# ==========================================================================

def train_baseline(y_train):
    """
    The number everything else has to beat. It predicts the same thing
    every single time: the average return in the training set.

    On direction accuracy that works out to the walkthrough's "always
    predict the majority class", because a constant prediction has one
    sign, so the score lands on whatever fraction of test labels share
    that sign. Usually around 52 percent, since stocks drift up.
    """
    constant = float(np.mean(y_train))

    def predict(X):
        return np.full(len(X), constant)

    return {"name": "Baseline (always predict training mean)",
            "predict": predict,
            "constant": constant}


# ==========================================================================
# model 2: the Assignment 2 forest, now a regressor
# ==========================================================================

def train_forest(X_train, y_train, n_trees=200, max_depth=5, seed=0):
    """
    Same forest as Assignment 2, same hyperparameters, swapped from
    Classifier to Regressor because the label is continuous now.

    I keep this in the table because the whole point of the project is
    finding out whether the network actually beats it. The walkthrough
    says it often does not, and a network that lands slightly behind is
    a perfectly good submission as long as I report it straight.

    Note it gets the unscaled features in the app. A forest splits one
    feature at a time, so scale does nothing to it either way, but I
    feed it the same scaled matrix as the network so the comparison is
    strictly apples to apples.
    """
    md = None if max_depth in (0, None) else int(max_depth)
    forest = RandomForestRegressor(
        n_estimators=int(n_trees),
        max_depth=md,
        random_state=seed,
        n_jobs=-1,
    )
    forest.fit(X_train, y_train)

    return {"name": "Assignment 2 random forest",
            "predict": forest.predict,
            "model": forest}


# ==========================================================================
# model 3: the network
# ==========================================================================

def train_ann(X_train, y_train, X_val, y_val,
              hidden=(32, 16), lr=0.001, epochs=200,
              patience=20, seed=0, on_epoch=None, name=None):
    """
    Feed forward network, built to the walkthrough's suggested settings:
        hidden 32 then 16, ReLU, one linear output, MSE loss,
        Adam at lr 0.001, early stopping on validation.

    Why I drive the epochs myself instead of letting sklearn do it:
    sklearn's own early_stopping carves its validation slice off at
    RANDOM, which on time series data is leak number two. My validation
    slice is already cut by date in trader_core, so I pass it in and
    score against it after every epoch.

    The trick for one-epoch-at-a-time is max_iter=1 with warm_start=True.
    Each fit() call then does a single pass and keeps the weights from
    the last one. sklearn complains every time that it did not converge,
    which is exactly what I asked for, so I silence that one warning.

    patience is how many epochs I let validation loss get worse before I
    stop and roll the weights back to the best one I saw. on_epoch is a
    callback the GUI uses to draw the loss curve while it trains. name
    overrides the row label, because the comparison table has two
    networks in it and they cannot both be called the same thing.

    Returns the usual predict dict plus the per epoch history.
    """
    net = MLPRegressor(
        hidden_layer_sizes=tuple(int(h) for h in hidden),
        activation="relu",
        solver="adam",
        learning_rate_init=float(lr),
        max_iter=1,
        warm_start=True,
        random_state=seed,
        batch_size=min(256, len(X_train)),
    )

    history = []
    best_val = np.inf
    best_weights = None
    best_epoch = 0
    since_improved = 0
    stopped_early = False

    for epoch in range(1, int(epochs) + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            net.fit(X_train, y_train)

        train_loss = float(np.mean((net.predict(X_train) - y_train) ** 2))
        val_loss = float(np.mean((net.predict(X_val) - y_val) ** 2))
        history.append({"epoch": epoch,
                        "train_loss": train_loss,
                        "val_loss": val_loss})

        if on_epoch is not None:
            on_epoch(epoch, train_loss, val_loss)

        if val_loss < best_val - 1e-12:
            best_val = val_loss
            # deep copy, because the next fit() writes over these arrays
            best_weights = (copy.deepcopy(net.coefs_),
                            copy.deepcopy(net.intercepts_))
            best_epoch = epoch
            since_improved = 0
        else:
            since_improved += 1
            if since_improved >= patience:
                stopped_early = True
                break

    # roll back to the best epoch. without this I am submitting whatever
    # the network looked like when it quit, which is the overfit one.
    if best_weights is not None:
        net.coefs_, net.intercepts_ = best_weights

    label = name or f"Feed-forward ANN {'-'.join(str(h) for h in hidden)}"
    return {"name": label,
            "predict": net.predict,
            "model": net,
            "history": history,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "stopped_early": stopped_early,
            "epochs_run": len(history)}


# ==========================================================================
# the comparison table
# ==========================================================================

def compare(models, X_test, y_test):
    """
    Score every model on the test set and hand back table rows.

    models is a list of the dicts the trainers above return. Order them
    the way the walkthrough does: baseline, forest, network without
    sentiment, network with sentiment. Reading down the direction column
    then tells the whole story in one glance.
    """
    rows = []
    for m in models:
        if m is None:
            continue
        scores = score_all(y_test, m["predict"](X_test))
        rows.append({"model": m["name"], **scores})
    return rows


def sanity_check(rows):
    """
    The walkthrough's tell: anything above 80 percent direction accuracy
    is a bug, not a discovery. This does not fix anything, it just puts
    the warning on screen so I cannot miss it.
    """
    warnings_found = []
    for r in rows:
        if r["direction"] > 0.80:
            warnings_found.append(
                f"{r['model']}: {r['direction']*100:.1f}% direction accuracy. "
                "That is too good. Check the four leaks before believing it.")
        if r["rank_corr"] > 0.90:
            warnings_found.append(
                f"{r['model']}: rank correlation {r['rank_corr']:.2f}. "
                "Near perfect ordering means the label got into the features.")
    return warnings_found
