"""Estimate home run probability from exit velocity and launch angle.

Reads the batted balls saved by ../exit-velocity/build_data.py and writes results.json.
Every prediction is out-of-fold, with folds split by hitter, so no hitter's
expected total comes from a model that was trained on their own batted balls.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 7
HOME_RUN = 3  # index in the source file's "results" list

src = json.loads((HERE.parent / "exit-velocity" / "data.json").read_text(encoding="utf-8"))
assert src["results"][HOME_RUN] == "Home run"
ev, la = np.array(src["ev"], float), np.array(src["la"], float)
player, team = np.array(src["p"]), np.array(src["t"])
y = (np.array(src["res"]) == HOME_RUN).astype(int)
X = np.column_stack([ev, la])


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression())


def boosted():
    return HistGradientBoostingClassifier(
        learning_rate=0.06, max_iter=150, max_leaf_nodes=15,
        min_samples_leaf=100, l2_regularization=1.0,
        early_stopping=False, random_state=SEED)


# Out-of-fold predictions for the baseline and both models
folds = list(GroupKFold(n_splits=5).split(X, y, groups=player))
pred = {k: np.zeros(len(y)) for k in ("League average", "Logistic regression", "Gradient boosting")}
for train, test in folds:
    assert not set(player[train]) & set(player[test])
    pred["League average"][test] = y[train].mean()
    for name, make in (("Logistic regression", logistic), ("Gradient boosting", boosted)):
        pred[name][test] = make().fit(X[train], y[train]).predict_proba(X[test])[:, 1]

metrics = [{
    "model": name,
    "log_loss": round(log_loss(y, p), 4),
    "brier": round(brier_score_loss(y, p), 4),
    "auc": round(roc_auc_score(y, p), 4),
    "expected": round(float(p.sum()), 1),
} for name, p in pred.items()]
p = pred["Gradient boosting"]

# Calibration: when the model says 30%, do about 30% leave the park?
calibration = []
for lo in np.arange(0, 1, 0.1):
    m = (p >= lo) & (p < lo + 0.1)
    if m.sum() >= 30:
        calibration.append([round(float(p[m].mean()), 4), round(float(y[m].mean()), 4), int(m.sum())])

# One row per hitter: name, teams, PA, batted balls, HR, expected HR, standard deviation
players = []
for i, (name, pa) in enumerate(src["players"]):
    m = player == i
    if not m.any():
        continue
    teams = [src["teams"][t] for t in np.unique(team[m])]
    players.append([name, "/".join(teams), pa, int(m.sum()), int(y[m].sum()),
                    round(float(p[m].sum()), 2), round(float(np.sqrt((p[m] * (1 - p[m])).sum())), 2)])

# Probability grid for the chart and calculator, from a model fit on every batted ball
grid_ev, grid_la = np.arange(80, 121), np.arange(0, 61)
final = boosted().fit(X, y)
gx = np.array([[e, a] for e in grid_ev for a in grid_la], float)
grid = final.predict_proba(gx)[:, 1].reshape(len(grid_ev), len(grid_la))

out = {
    "season": src["season"], "batted_balls": len(y), "home_runs": int(y.sum()),
    "metrics": metrics, "calibration": calibration, "players": players,
    "grid": {"ev": grid_ev.tolist(), "la": grid_la.tolist(), "p": grid.round(3).tolist()},
}
assert sum(r[4] for r in players) == out["home_runs"]
(HERE / "results.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

for r in metrics:
    print(r)
print("calibration", calibration)
