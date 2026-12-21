"""Follow-up check (done after the report): are the model comparisons fair if every feature-based model
also receives the three gap features? Same customers, splits, seeds and cost rule as run_experiments.py.
Hyper-parameters come from tune.py and are not re-tuned for the 45-feature versions of LR and SVM.
The LSTM is not included because it reads daily sequences, not a feature table.
Writes results/tables/gap_features_all_models.csv (one row per model, feature set and seed)."""
import json
import os
import pandas as pd
from data import load_raw, build_features, tuning_split, eval_split, ROOT
from core import TabModel, best_threshold, evaluate

RES = os.path.join(ROOT, "results")
MODELS = [("Logistic Regression", "lr", "lr"), ("RBF-SVM", "svm", "svm"),
          ("XGBoost (settings tuned on 42 features)", "xgb", "xgb"),
          ("XGBoost (settings tuned on 45 features)", "xgb", "xgb_gap")]

X, y, dates = load_raw()
pool, _ = tuning_split(y, 12345)
F = build_features(X, dates, with_gap=True)
ALL = list(F.columns)
NO_GAP = [c for c in ALL if not c.startswith("gap_")]
best = json.load(open(os.path.join(RES, "best_params.json")))

rows = []
for seed in range(5):
    tr, va, te = eval_split(pool, y, seed)
    for name, kind, key in MODELS:
        for cols in (NO_GAP, ALL):
            Z = F[cols].values
            m = TabModel(kind, best[key], seed).fit(Z[tr], y[tr], Z[va], y[va])
            s_va, s_te = m.score(Z[va]), m.score(Z[te])
            e = evaluate(y[te], s_te, best_threshold(s_va, y[va]), best_threshold(s_va, y[va], mode="f1"))
            rows.append({"model": name, "n_features": len(cols), "seed": seed, "pr_auc": e["pr_auc"],
                         "roc_auc": e["roc_auc"], "precision": e["precision_cost"],
                         "recall": e["recall_cost"], "cost": e["cost"]})
    print("seed", seed, "done", flush=True)

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "tables", "gap_features_all_models.csv"), index=False)
print(out.groupby(["model", "n_features"])[["pr_auc", "roc_auc", "precision", "recall", "cost"]].mean().round(3).to_string())
