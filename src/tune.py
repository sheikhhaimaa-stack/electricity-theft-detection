"""Hyper-parameter search on a DISJOINT tuning partition (20% of customers) that is never used for evaluation.
Writes results/best_params.json. Selection criterion: validation PR-AUC (threshold-free)."""
import json, os, time, itertools
import numpy as np
from sklearn.model_selection import train_test_split, ParameterSampler
from sklearn.metrics import average_precision_score
from data import load_raw, build_features, series_for_lstm, impute, tuning_split, ROOT
from core import TabModel, LSTMModel

SEED = 12345
X, y, dates = load_raw()
_, tune = tuning_split(y, SEED)
Xr = X[tune]; yt = y[tune]
F = build_features(Xr, dates, with_gap=True)
cons_cols = [c for c in F.columns if not c.startswith("gap_")]
S = series_for_lstm(impute(Xr))
tr, va = train_test_split(np.arange(len(tune)), test_size=0.3, stratify=yt, random_state=SEED)
print(f"tuning partition: {len(tune)} customers, {yt.sum()} theft; train {len(tr)} / val {len(va)}")
best = {}

def ap(m, Xv): return average_precision_score(yt[va], m.score(Xv))

# logistic regression
res = []
for C in (0.01, 0.1, 1, 10):
    m = TabModel("lr", {"C": C}, SEED).fit(F.iloc[tr][cons_cols].values, yt[tr]); res.append((ap(m, F.iloc[va][cons_cols].values), {"C": C}))
best["lr"] = max(res, key=lambda r: r[0])[1]; print("lr", max(res, key=lambda r: r[0]))

# RBF-SVM
res = []
for C, g in itertools.product((1, 10, 100), (0.003, 0.01, 0.03)):
    t0 = time.time(); m = TabModel("svm", {"C": C, "gamma": g}, SEED).fit(F.iloc[tr][cons_cols].values, yt[tr])
    res.append((ap(m, F.iloc[va][cons_cols].values), {"C": C, "gamma": g})); print("svm", res[-1], f"{time.time()-t0:.0f}s")
best["svm"] = max(res, key=lambda r: r[0])[1]

# XGBoost (with and without gap features), random search
space = {"max_depth": [3, 4, 5, 6, 8], "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.5, 0.7, 0.9], "min_child_weight": [1, 3, 5], "reg_lambda": [1, 5, 10],
         "scale_pos_weight": [1, 3, 5, 10]}
for name, cols in (("xgb", cons_cols), ("xgb_gap", list(F.columns))):
    res = []
    for p in ParameterSampler(space, n_iter=20, random_state=SEED):
        m = TabModel("xgb", {**p, "n_estimators": 600}, SEED).fit(F.iloc[tr][cols].values, yt[tr], F.iloc[va][cols].values, yt[va])
        res.append((ap(m, F.iloc[va][cols].values), p))
    best[name] = max(res, key=lambda r: r[0])[1]; print(name, max(res, key=lambda r: r[0]))

# LSTM small grid
res = []
for h, lr in itertools.product((32, 64), (1e-3, 3e-3)):
    t0 = time.time(); m = LSTMModel({"hidden": h, "lr": lr}, SEED, max_epochs=8, patience=3).fit(S[tr], yt[tr], S[va], yt[va])
    res.append((ap(m, S[va]), {"hidden": h, "lr": lr})); print("lstm", res[-1], f"{time.time()-t0:.0f}s")
best["lstm"] = max(res, key=lambda r: r[0])[1]
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(best, open(os.path.join(ROOT, "results", "best_params.json"), "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(best, indent=2, default=str))
