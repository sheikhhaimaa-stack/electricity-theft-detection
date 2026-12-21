"""Exploratory analysis of SGCC: size, class balance, missing values, noise. Writes figures/tables to results/."""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_raw, gap_features, impute, ROOT

RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

X, y, dates = load_raw()
n, t = X.shape
G = gap_features(X)
G["y"] = y
neg = (X < 0).sum()
allnan = int(np.isnan(X).all(1).sum())
info = {
    "customers": int(n), "days": int(t), "start": str(dates[0].date()), "end": str(dates[-1].date()),
    "theft": int(y.sum()), "normal": int((1 - y).sum()), "theft_rate": float(y.mean()),
    "imbalance_ratio": float((1 - y).sum() / y.sum()),
    "readings_total": int(X.size), "readings_nan_pct": float(np.isnan(X).mean() * 100),
    "negative_readings": int(neg), "customers_all_nan": allnan,
    "customers_all_nan_theft_rate": float(y[np.isnan(X).all(1)].mean()) if allnan else None,
    "missing_frac_mean_normal": float(G.loc[G.y == 0, "gap_frac_missing"].mean()),
    "missing_frac_mean_theft": float(G.loc[G.y == 1, "gap_frac_missing"].mean()),
    "missing_frac_median_normal": float(G.loc[G.y == 0, "gap_frac_missing"].median()),
    "missing_frac_median_theft": float(G.loc[G.y == 1, "gap_frac_missing"].median()),
    "customers_gt50pct_missing": int((G.gap_frac_missing > 0.5).sum()),
    "zero_readings_pct": float((X == 0).mean() * 100),
}
A = impute(X)
mean_raw = np.nanmean(np.where(X < 0, np.nan, X), axis=1)
info["mean_daily_kwh_normal"] = float(np.nanmean(mean_raw[y == 0]))
info["mean_daily_kwh_theft"] = float(np.nanmean(mean_raw[y == 1]))
info["max_raw_reading"] = float(np.nanmax(X))
info["outliers_gt_mean_plus_3sd_pct"] = float(((X > (np.nanmean(X, 1) + 3 * np.nanstd(X, 1))[:, None])).mean() * 100)
json.dump(info, open(os.path.join(RES, "eda_stats.json"), "w"), indent=2)
print(json.dumps(info, indent=2))

# Fig 1: class balance + missingness
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
ax[0].bar(["Normal", "Theft"], [info["normal"], info["theft"]], color=["#4c72b0", "#c44e52"])
ax[0].set_ylabel("Customers"); ax[0].set_title("(a) Class balance")
for i, v in enumerate([info["normal"], info["theft"]]):
    ax[0].text(i, v, f"{v:,}", ha="center", va="bottom")
ax[1].hist(G.loc[G.y == 0, "gap_frac_missing"], bins=40, alpha=.7, label="Normal", density=True, color="#4c72b0")
ax[1].hist(G.loc[G.y == 1, "gap_frac_missing"], bins=40, alpha=.7, label="Theft", density=True, color="#c44e52")
ax[1].set_xlabel("Fraction of days missing"); ax[1].set_title("(b) Missing readings"); ax[1].legend()
miss_day = (np.isnan(X)).mean(0)
ax[2].plot(dates, miss_day, lw=.8, color="k")
ax[2].set_ylabel("Fraction of customers missing"); ax[2].set_title("(c) Missingness over time")
ax[2].tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_eda_balance_missing.png")); plt.close()

# Fig 2: mean profiles per class (monthly) and example customers
ym = pd.Series(dates.to_period("M").astype(str))
months = ym.unique()
Mn = np.stack([A[:, (ym == m).values].mean(1) for m in months], axis=1)
fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
for lab, c, nm in [(0, "#4c72b0", "Normal"), (1, "#c44e52", "Theft")]:
    mu = Mn[y == lab].mean(0); sd = Mn[y == lab].std(0) / np.sqrt((y == lab).sum())
    ax[0].plot(range(len(months)), mu, color=c, label=nm); ax[0].fill_between(range(len(months)), mu - 1.96 * sd, mu + 1.96 * sd, color=c, alpha=.2)
ax[0].set_xticks(range(0, len(months), 6)); ax[0].set_xticklabels(months[::6], rotation=30)
ax[0].set_ylabel("Mean daily kWh (imputed)"); ax[0].set_title("(a) Monthly mean by class"); ax[0].legend()
rng = np.random.default_rng(0)
for lab, c in [(0, "#4c72b0"), (1, "#c44e52")]:
    i = rng.choice(np.where((y == lab) & (G.gap_frac_missing.values < .05))[0])
    ax[1].plot(dates, A[i] + (6 if lab else 0) * 0, color=c, lw=.6, alpha=.9, label=("Theft" if lab else "Normal") + " example")
ax[1].set_title("(b) Example daily series"); ax[1].legend(); ax[1].tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_eda_profiles.png")); plt.close()
print("figures written")
