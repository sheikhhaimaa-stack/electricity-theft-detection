"""Aggregate results: tables (mean +- std), significance tests, cost sensitivity, ablation, robustness,
interpretability (SHAP) and error analysis. Writes results/tables/*.csv and results/fig_*.png."""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, confusion_matrix
from data import load_raw, build_features, ROOT
from core import C_FP, C_FN, cost_per_customer

RES = os.path.join(ROOT, "results")
TB = os.path.join(RES, "tables")
os.makedirs(TB, exist_ok=True)
plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "axes.grid": True, "grid.alpha": .3})
runs = pd.read_csv(os.path.join(RES, "runs.csv"))
rob = pd.read_csv(os.path.join(RES, "robustness.csv"))
X, y, dates = load_raw()
NICE = {"baseline_lr": "Baseline LR", "xgb": "XGBoost (M1)", "svm_rbf": "RBF-SVM (M2)", "lstm": "LSTM (M3)",
        "proposed_gapxgb": "Proposed Gap-XGB"}
MAIN = [m for m in NICE if m in runs.model.unique()]
seeds = sorted(runs.seed.unique())


def ms(df, col, fmt="{:.3f}"):
    return f"{fmt.format(df[col].mean())} ± {fmt.format(df[col].std(ddof=1))}"


# ------------------------------------------------------------------ 1. main table
rows = []
for m in MAIN:
    d = runs[runs.model == m]
    rows.append({"Model": NICE[m], "PR-AUC": ms(d, "pr_auc"), "ROC-AUC": ms(d, "roc_auc"),
                 "Precision": ms(d, "precision_cost"), "Recall": ms(d, "recall_cost"), "F1": ms(d, "f1_cost"),
                 "F1 (F1-opt thr)": ms(d, "f1_f1"),
                 "Cost/customer": ms(d, "cost"), "Saving vs best trivial (%)": ms(d, "cost_saving_pct", "{:.1f}"),
                 "Flag rate": ms(d, "flag_rate")})
main_tbl = pd.DataFrame(rows)
main_tbl.to_csv(os.path.join(TB, "main_results.csv"), index=False)
print("\n== MAIN (mean ± std over", len(seeds), "seeds)\n", main_tbl.to_string(index=False))

# ------------------------------------------------------------------ 2. resource profile
meta = json.load(open(os.path.join(RES, "run_meta.json"))) if os.path.exists(os.path.join(RES, "run_meta.json")) else {}
rows = []
for m in MAIN:
    d = runs[runs.model == m]
    rows.append({"Model": NICE[m], "Train time (s)": ms(d, "train_time_s", "{:.1f}"),
                 "Inference (s / 1000 cust.)": ms(d, "infer_s_per_1000", "{:.4f}"),
                 "Model size (KB)": f"{d.model_size_kb.dropna().iloc[0]:.0f}" if d.model_size_kb.notna().any() else "n/a",
                 "Inputs": int(d.n_features.iloc[0])})
res_tbl = pd.DataFrame(rows)
res_tbl.to_csv(os.path.join(TB, "resource_profile.csv"), index=False)
print("\n== RESOURCES (feature extraction %.2f s / 1000 customers)\n" % meta.get("feature_extraction_s_per_1000", float("nan")), res_tbl.to_string(index=False))

# ------------------------------------------------------------------ 3. significance (proposed vs others, paired over seeds)
P = "proposed_gapxgb"
rows = []
for m in MAIN:
    if m == P:
        continue
    for metric in ("pr_auc", "cost", "f1_cost"):
        a = runs[runs.model == P].sort_values("seed")[metric].values
        b = runs[runs.model == m].sort_values("seed")[metric].values
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        t_p = stats.ttest_rel(a, b).pvalue if n > 1 else np.nan
        try:
            w_p = stats.wilcoxon(a, b).pvalue
        except ValueError:
            w_p = np.nan
        rows.append({"Comparison": f"Proposed vs {NICE[m]}", "Metric": metric, "Mean diff (prop - other)": (a - b).mean(),
                     "paired t-test p": t_p, "Wilcoxon p": w_p, "n seeds": n})
sig = pd.DataFrame(rows)
sig.to_csv(os.path.join(TB, "significance_paired.csv"), index=False)
print("\n== SIGNIFICANCE (note: with n=5 the smallest possible two-sided Wilcoxon p is 0.0625)\n", sig.round(4).to_string(index=False))

# McNemar on seed-0 test set (cost-optimal decisions)
def load_sc(m, s):
    z = np.load(os.path.join(RES, "scores", f"{m}_s{s}.npz"))
    return z
rows = []
for m in MAIN:
    if m == P:
        continue
    za, zb = load_sc(P, seeds[0]), load_sc(m, seeds[0])
    yt = y[za["te_idx"]]
    pa, pb = (za["s_te"] >= za["thr_cost"]), (zb["s_te"] >= zb["thr_cost"])
    ca, cb = (pa == yt), (pb == yt)
    b01, b10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = stats.binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    rows.append({"Comparison": f"Proposed vs {NICE[m]}", "prop right/other wrong": b01, "prop wrong/other right": b10, "McNemar exact p": p})
mc = pd.DataFrame(rows)
mc.to_csv(os.path.join(TB, "mcnemar_seed0.csv"), index=False)
print("\n== McNEMAR (seed 0 test set)\n", mc.round(4).to_string(index=False))

# ------------------------------------------------------------------ 4. cost sensitivity
rows = []
for m in MAIN:
    d = runs[runs.model == m]
    r = {"Model": NICE[m]}
    for rr in (5, 10, 20):
        r[f"cost @FN/FP={rr}"] = ms(d, f"cost_r{rr}")
        r[f"saving% @{rr}"] = f"{(100*(1-d[f'cost_r{rr}']/d[f'cost_trivial_r{rr}'])).mean():.1f}"
    r["cost @0.5 thr (no cost tuning)"] = ms(d, "cost_default_thr")
    rows.append(r)
cs = pd.DataFrame(rows)
cs.to_csv(os.path.join(TB, "cost_sensitivity.csv"), index=False)
print("\n== COST SENSITIVITY\n", cs.to_string(index=False))

# ------------------------------------------------------------------ 5. ablation
ab = runs[runs.model.str.startswith("abl_") | (runs.model == P) | (runs.model == "xgb")]
if ab.model.str.startswith("abl_").any():
    label = {P: "Full proposed (cons.+gap, cls-wt, interp.)", "xgb": "− gap features (=M1)", "abl_gap_only": "gap features only",
             "abl_no_class_weight": "− class weighting", "abl_smote": "SMOTE instead of class weighting",
             "abl_zero_impute": "zero-fill instead of interpolation", "abl_drop_stats": "− stats group",
             "abl_drop_trend": "− trend group", "abl_drop_weekly": "− weekly group", "abl_drop_season": "− seasonal group",
             "abl_drop_fft": "− FFT group"}
    rows = []
    base = runs[runs.model == P].sort_values("seed")
    for m, nm in label.items():
        d = ab[ab.model == m].sort_values("seed")
        if d.empty:
            continue
        n = min(len(d), len(base))
        dc = d.cost.values[:n] - base.cost.values[:n]
        pv = stats.ttest_rel(d.cost.values[:n], base.cost.values[:n]).pvalue if (m != P and n > 1) else np.nan
        rows.append({"Variant": nm, "PR-AUC": ms(d, "pr_auc"), "Recall": ms(d, "recall_cost"), "Precision": ms(d, "precision_cost"),
                     "Cost/customer": ms(d, "cost"), "Δcost vs full": f"{dc.mean():+.3f}", "paired t p (cost)": pv})
    abl = pd.DataFrame(rows)
    abl.to_csv(os.path.join(TB, "ablation.csv"), index=False)
    print("\n== ABLATION\n", abl.round(4).to_string(index=False))

# ------------------------------------------------------------------ 6. robustness
rb = rob.groupby(["model", "perturbation", "level"]).agg(pr_auc=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
                                                         cost=("cost", "mean"), cost_sd=("cost", "std"),
                                                         recall=("recall_cost", "mean"), flag_rate=("flag_rate", "mean"),
                                                         trivial=("cost_trivial_best", "mean")).reset_index()
clean = runs.groupby("model").agg(pr_auc=("pr_auc", "mean"), cost=("cost", "mean"), recall=("recall_cost", "mean"),
                                  flag_rate=("flag_rate", "mean")).reset_index()
clean["perturbation"], clean["level"] = "clean", 0.0
rb_full = pd.concat([clean[clean.model.isin(MAIN)], rb]).sort_values(["model", "perturbation", "level"])
rb_full["model"] = rb_full.model.map(NICE)
rb_full.to_csv(os.path.join(TB, "robustness.csv"), index=False)
piv = rb.pivot_table(index=["perturbation", "level"], columns="model", values="pr_auc")
piv = piv[[m for m in MAIN if m in piv.columns]].rename(columns=NICE)
piv = piv.sort_index()
piv.to_csv(os.path.join(TB, "robustness_prauc_pivot.csv"))
pivc = rb.pivot_table(index=["perturbation", "level"], columns="model", values="cost")
pivc = pivc[[m for m in MAIN if m in pivc.columns]].rename(columns=NICE)
pivc.to_csv(os.path.join(TB, "robustness_cost_pivot.csv"))
print("\n== ROBUSTNESS PR-AUC\n", piv.round(3).to_string(), "\n== ROBUSTNESS COST (clean thresholds)\n", pivc.round(3).to_string())

# ------------------------------------------------------------------ figures
col = {"baseline_lr": "#8c8c8c", "xgb": "#4c72b0", "svm_rbf": "#dd8452", "lstm": "#55a868", "proposed_gapxgb": "#c44e52"}
s0 = seeds[0]
# F1 PR curves
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for m in MAIN:
    z = load_sc(m, s0)
    p, r, _ = precision_recall_curve(y[z["te_idx"]], z["s_te"])
    ax.plot(r, p, color=col[m], label=NICE[m], lw=1.2)
ax.axhline(y[load_sc(P, s0)["te_idx"]].mean(), color="k", ls=":", lw=.8, label="No-skill")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=6)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_pr_curves.png")); plt.close()

# confusion matrices at cost-optimal threshold (seed 0): baseline, M1, proposed
fig, axes = plt.subplots(1, 3, figsize=(7, 2.3))
for ax, m in zip(axes, ["baseline_lr", "xgb", P]):
    if m not in MAIN:
        continue
    z = load_sc(m, s0)
    cm = confusion_matrix(y[z["te_idx"]], (z["s_te"] >= z["thr_cost"]).astype(int))
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred normal", "Pred theft"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Theft"])
    ax.set_title(NICE[m], fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_confusion.png")); plt.close()

# cost vs flag rate (test, seed 0) with validation-chosen threshold marked
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for m in MAIN:
    z = load_sc(m, s0)
    yt = y[z["te_idx"]]; o = np.argsort(-z["s_te"]); yy = yt[o]
    k = np.arange(0, len(yy) + 1)
    fn = yy.sum() - np.concatenate([[0], np.cumsum(yy)]); fp = k - np.concatenate([[0], np.cumsum(yy)])
    ax.plot(k / len(yy), (C_FP * fp + C_FN * fn) / len(yy), color=col[m], label=NICE[m], lw=1.1)
    ax.plot((z["s_te"] >= z["thr_cost"]).mean(), cost_per_customer(yt, (z["s_te"] >= z["thr_cost"]).astype(int)), "o", color=col[m], ms=4)
ax.set_xlim(0, .6); ax.set_ylim(.4, 1.1)
ax.set_xlabel("Fraction of customers inspected"); ax.set_ylabel("Cost per customer"); ax.legend(fontsize=6)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_cost_curves.png")); plt.close()

# robustness
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
for ax, (kind, title, xl) in zip(axes, [("noise", "Gaussian noise", "σ"), ("random_missing", "Random missing", "fraction"),
                                       ("outage", "3 outages", "days each"), ("level_shift", "Level shift", "× scale")]):
    for m in MAIN:
        d = rb[(rb.model == m) & (rb.perturbation == kind)].sort_values("level")
        c0 = clean[clean.model == m].pr_auc.iloc[0]
        ax.plot([d.level.min() * 0 + (1.0 if kind == "level_shift" else 0)] + list(d.level), [c0] + list(d.pr_auc), "o-", color=col[m], ms=3, lw=1, label=NICE[m])
    ax.set_title(title, fontsize=8); ax.set_xlabel(xl)
axes[0].set_ylabel("Test PR-AUC")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=6, frameon=False)
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(os.path.join(RES, "fig_robustness.png")); plt.close()

# ablation bar
if os.path.exists(os.path.join(TB, "ablation.csv")):
    a = pd.read_csv(os.path.join(TB, "ablation.csv"))
    a["c"] = a["Cost/customer"].str.split(" ± ").str[0].astype(float)
    a["sd"] = a["Cost/customer"].str.split(" ± ").str[1].astype(float)
    a = a.iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.barh(a.Variant, a.c, xerr=a.sd, color=["#c44e52" if v.startswith("Full") else "#4c72b0" for v in a.Variant], capsize=2)
    ax.set_xlim(a.c.min() * .85, a.c.max() * 1.05); ax.set_xlabel("Test cost per customer (lower is better)")
    plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_ablation.png")); plt.close()

# ------------------------------------------------------------------ interpretability: SHAP on proposed (seed 0)
import joblib, shap
mp = os.path.join(ROOT, "models", f"{P}_seed{s0}.joblib")
if os.path.exists(mp):
    mdl = joblib.load(mp)
    z = load_sc(P, s0)
    te = z["te_idx"]
    F = build_features(X[te], dates, with_gap=True)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(te), 2000, replace=False)
    expl = shap.TreeExplainer(mdl)
    sv = expl(F.iloc[sub])
    plt.figure(figsize=(4.2, 3.6))
    shap.plots.beeswarm(sv, max_display=12, show=False, plot_size=None)
    plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_shap_beeswarm.png")); plt.close()
    imp = pd.Series(np.abs(sv.values).mean(0), index=F.columns).sort_values(ascending=False)
    imp.head(15).to_csv(os.path.join(TB, "shap_top15.csv"), header=["mean|SHAP|"])
    print("\n== SHAP top 10\n", imp.head(10).round(4).to_string())
    grp = imp.groupby(lambda c: c.split("_")[0]).sum().sort_values(ascending=False)
    grp.to_csv(os.path.join(TB, "shap_by_group.csv"), header=["sum mean|SHAP|"])
    print("\n== SHAP by feature group\n", (grp / grp.sum()).round(3).to_string())

    # -------------------------------------------------------------- error analysis (seed 0, proposed)
    yt = y[te]
    pred = (z["s_te"] >= z["thr_cost"]).astype(int)
    F["y"], F["pred"] = yt, pred
    F["outcome"] = np.select([(yt == 1) & (pred == 1), (yt == 1) & (pred == 0), (yt == 0) & (pred == 1)], ["TP", "FN", "FP"], "TN")
    cols = ["stats_mean", "stats_cv", "season_strength", "trend_slope", "stats_zero_frac", "gap_frac_missing", "gap_longest_gap"]
    ea = F.groupby("outcome")[cols].median().round(3)
    ea["n"] = F.groupby("outcome").size()
    ea.to_csv(os.path.join(TB, "error_analysis_profiles.csv"))
    print("\n== ERROR ANALYSIS: median feature by outcome (seed 0, proposed)\n", ea.to_string())
    # performance by missingness band: do gap features help only through a missingness shortcut?
    bands = pd.cut(F.gap_frac_missing, [-.01, .1, .3, .6, 1.0], labels=["<10%", "10-30%", "30-60%", ">60%"])
    from sklearn.metrics import average_precision_score
    rows = []
    zx = load_sc("xgb", s0)
    assert (zx["te_idx"] == te).all()
    for b in bands.cat.categories:
        mk = (bands == b).values
        if yt[mk].sum() < 5:
            continue
        rows.append({"missing band": b, "n": int(mk.sum()), "theft rate": yt[mk].mean(),
                     "PR-AUC proposed": average_precision_score(yt[mk], z["s_te"][mk]),
                     "PR-AUC XGB (no gap)": average_precision_score(yt[mk], zx["s_te"][mk]),
                     "recall proposed": ((pred == 1) & (yt == 1))[mk].sum() / yt[mk].sum()})
    pd.DataFrame(rows).round(3).to_csv(os.path.join(TB, "by_missing_band.csv"), index=False)
    print("\n== BY MISSING-DATA BAND (seed 0)\n", pd.DataFrame(rows).round(3).to_string(index=False))
print("\nanalysis complete")
