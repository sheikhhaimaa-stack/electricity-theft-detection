"""Main experiment: baseline + 3 methods + proposed method (+ ablations) over repeated stratified splits.

Per seed: stratified 60/20/20 train/val/test split of the evaluation pool (80% of customers; the other
20% is the tuning partition used only by tune.py). Thresholds (cost-optimal and F1-optimal) are chosen on
validation scores only. Scores are saved to results/scores/ so every table can be regenerated.
Robustness: every main model is also scored on perturbed copies of the raw test readings.
Usage: python src/run_experiments.py [--seeds 0 1 2 3 4] [--skip-lstm] [--no-ablation]
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
from data import (load_raw, build_features, series_for_lstm, impute, feature_groups, tuning_split,
                  eval_split, gap_features, consumption_features, ROOT)
from core import (TabModel, LSTMModel, best_threshold, evaluate, perturb, RATIOS, C_FP, C_FN)

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--skip-lstm", action="store_true")
ap.add_argument("--no-ablation", action="store_true")
args = ap.parse_args()

RES = os.path.join(ROOT, "results")
SC = os.path.join(RES, "scores")
MD = os.path.join(ROOT, "models")
for d in (RES, SC, MD):
    os.makedirs(d, exist_ok=True)
BP = json.load(open(os.path.join(RES, "best_params.json")))

X, y, dates = load_raw()
pool, _ = tuning_split(y, 12345)
t0 = time.time()
F_all = build_features(X, dates, with_gap=True)
t_feat = (time.time() - t0) / len(X) * 1000
A_all = impute(X)
S_all = series_for_lstm(A_all)
cons_cols = [c for c in F_all.columns if not c.startswith("gap_")]
all_cols = list(F_all.columns)
groups = feature_groups(all_cols)
print(f"features {F_all.shape}, extraction {t_feat:.2f}s per 1000 customers", flush=True)
F_zero = None  # built lazily for the zero-imputation ablation

# ---- specification of every model/variant: (kind, columns, params-key, extra)
spec = {
    "baseline_lr":   dict(kind="lr",  cols=cons_cols, bp="lr"),
    "svm_rbf":       dict(kind="svm", cols=cons_cols, bp="svm"),
    "xgb":           dict(kind="xgb", cols=cons_cols, bp="xgb"),
    "lstm":          dict(kind="lstm"),
    "proposed_gapxgb": dict(kind="xgb", cols=all_cols, bp="xgb_gap"),
}
if not args.no_ablation:
    spec["abl_gap_only"] = dict(kind="xgb", cols=groups["gap"], bp="xgb_gap")
    spec["abl_no_class_weight"] = dict(kind="xgb", cols=all_cols, bp="xgb_gap", over={"scale_pos_weight": 1})
    spec["abl_smote"] = dict(kind="xgb", cols=all_cols, bp="xgb_gap", over={"scale_pos_weight": 1}, smote=True)
    spec["abl_zero_impute"] = dict(kind="xgb", cols=all_cols, bp="xgb_gap", zero=True)
    for g in ("stats", "trend", "weekly", "season", "fft"):
        spec[f"abl_drop_{g}"] = dict(kind="xgb", cols=[c for c in all_cols if c not in groups[g]], bp="xgb_gap")
MAIN = ["baseline_lr", "svm_rbf", "xgb", "lstm", "proposed_gapxgb"]
if args.skip_lstm:
    spec.pop("lstm"); MAIN.remove("lstm")

PERT = [("noise", 0.1), ("noise", 0.3), ("random_missing", 0.1), ("random_missing", 0.3),
        ("outage", 14), ("outage", 60), ("level_shift", 1.3)]

rows, rob_rows = [], []
runs_path, rob_path = os.path.join(RES, "runs.csv"), os.path.join(RES, "robustness.csv")
if os.path.exists(runs_path):
    rows = pd.read_csv(runs_path).to_dict("records")
if os.path.exists(rob_path):
    rob_rows = pd.read_csv(rob_path).to_dict("records")
done = {(r["model"], r["seed"]) for r in rows}

for seed in args.seeds:
    tr, va, te = eval_split(pool, y, seed)
    print(f"\n=== seed {seed}: train {len(tr)} ({y[tr].sum()} theft) val {len(va)} test {len(te)} ({y[te].sum()} theft)", flush=True)
    for name, sp in spec.items():
        if (name, seed) in done:
            continue
        t_start = time.time()
        if sp["kind"] == "lstm":
            m = LSTMModel(BP["lstm"], seed).fit(S_all[tr], y[tr], S_all[va], y[va])
            s_va, s_te = m.score(S_all[va]), m.score(S_all[te])
            getX = None
        else:
            Fsrc = F_all
            if sp.get("zero"):
                if F_zero is None:
                    F_zero = build_features(X, dates, with_gap=True, impute_mode="zero")
                Fsrc = F_zero
            cols = sp["cols"]
            params = {**BP[sp["bp"]], **sp.get("over", {})} if sp["kind"] != "lr" and sp["kind"] != "svm" else BP[sp["bp"]]
            m = TabModel(sp["kind"], params, seed, smote=sp.get("smote", False))
            m.fit(Fsrc.iloc[tr][cols].values, y[tr], Fsrc.iloc[va][cols].values, y[va])
            s_va, s_te = m.score(Fsrc.iloc[va][cols].values), m.score(Fsrc.iloc[te][cols].values)
        # thresholds from validation only
        thr_c = best_threshold(s_va, y[va], C_FP, C_FN, "cost")
        thr_f = best_threshold(s_va, y[va], mode="f1")
        thr_r = {r: best_threshold(s_va, y[va], 1.0, float(r), "cost") for r in RATIOS}
        met = evaluate(y[te], s_te, thr_c, thr_f, thr_r)
        # default-threshold cost (what you would get without cost-sensitive thresholding)
        default_thr = 0.0 if sp["kind"] == "svm" else 0.5
        met["cost_default_thr"] = float(((s_te >= default_thr) & (y[te] == 0)).sum() * C_FP + ((s_te < default_thr) & (y[te] == 1)).sum() * C_FN) / len(te)
        # resource profile (inference latency per 1000 customers, features excluded; features reported separately)
        if sp["kind"] == "lstm":
            Xin = S_all[te[:1000]]
        else:
            Xin = Fsrc.iloc[te[:1000]][cols].values
        t1 = time.time(); m.score(Xin); lat = (time.time() - t1) / len(Xin) * 1000
        ext = ".pt" if sp["kind"] == "lstm" else ".joblib"
        size = m.size_kb(os.path.join(MD, f"{name}_seed{seed}{ext}")) if (seed == args.seeds[0] and name in MAIN) else float("nan")
        met.update(model=name, seed=seed, train_time_s=m.train_time, infer_s_per_1000=lat, model_size_kb=size,
                   n_features=len(sp.get("cols", [])) if sp["kind"] != "lstm" else 147 * 7,
                   thr_cost=thr_c, thr_f1=thr_f)
        rows.append(met)
        np.savez_compressed(os.path.join(SC, f"{name}_s{seed}.npz"), va_idx=va, te_idx=te, s_va=s_va, s_te=s_te,
                            thr_cost=thr_c, thr_f1=thr_f)
        print(f"  {name:22s} PR-AUC {met['pr_auc']:.3f} AUC {met['roc_auc']:.3f} P {met['precision_cost']:.3f} R {met['recall_cost']:.3f} "
              f"F1 {met['f1_cost']:.3f} cost {met['cost']:.3f} (trivial {met['cost_trivial_best']:.3f}) train {m.train_time:.0f}s [{time.time()-t_start:.0f}s]", flush=True)

        # ---- robustness (main models only): perturb RAW test readings, re-extract features, reuse clean thresholds
        if name in MAIN:
            for kind, lvl in PERT:
                Xp = perturb(X[te], kind, lvl, seed)
                if sp["kind"] == "lstm":
                    sp_te = m.score(series_for_lstm(impute(Xp)))
                else:
                    Fp = build_features(Xp, dates, with_gap=True)
                    sp_te = m.score(Fp[cols].values)
                r = evaluate(y[te], sp_te, thr_c, thr_f)
                rob_rows.append(dict(model=name, seed=seed, perturbation=kind, level=lvl, pr_auc=r["pr_auc"], roc_auc=r["roc_auc"],
                                     recall_cost=r["recall_cost"], precision_cost=r["precision_cost"], f1_cost=r["f1_cost"],
                                     cost=r["cost"], cost_trivial_best=r["cost_trivial_best"], flag_rate=r["flag_rate"]))
        pd.DataFrame(rows).to_csv(runs_path, index=False)
        pd.DataFrame(rob_rows).to_csv(rob_path, index=False)
json.dump({"feature_extraction_s_per_1000": t_feat, "cost_fp": C_FP, "cost_fn": C_FN}, open(os.path.join(RES, "run_meta.json"), "w"))
print("done")
