"""Data loading, leakage-free per-customer preprocessing and feature engineering for SGCC.

Every operation here works on ONE customer row at a time (interpolation, winsorising,
feature extraction), so nothing is learned from other customers and nothing can leak
between train and test. Population-level steps (scaling, resampling) live in models.py
and are always fit on the training split only.
"""
import os
import time
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RAW_CSV = os.path.join(DATA_DIR, "raw", "data.csv")
CACHE = os.path.join(DATA_DIR, "sgcc_sorted.npz")


def load_raw():
    """Return raw (N, T) float32 array with NaN for missing, labels y, and dates.
    Date columns in the CSV are sorted as strings, so they are re-ordered chronologically."""
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return z["X"], z["y"], pd.to_datetime(z["dates"])
    if not os.path.exists(RAW_CSV):
        raise FileNotFoundError(
            f"{RAW_CSV} not found. Run `python src/download_data.py` first (see README.txt).")
    df = pd.read_csv(RAW_CSV)
    dates = pd.to_datetime(df.columns[2:], format="%Y/%m/%d")
    order = np.argsort(dates.values)
    X = df.iloc[:, 2:].to_numpy(dtype=np.float32)[:, order]
    y = df["FLAG"].to_numpy(dtype=np.int8)
    dates = dates[order]
    np.savez_compressed(CACHE, X=X, y=y, dates=dates.values.astype("datetime64[D]"))
    return X, y, dates


# --------------------------------------------------------------------------- gap features
def gap_features(X):
    """Meter-gap features computed from the RAW array (before any imputation).
    A reading is 'missing' if it is NaN or negative (physically impossible)."""
    m = np.isnan(X) | (X < 0)
    n, t = m.shape
    frac = m.mean(1)
    run = np.zeros(n, dtype=np.int32)
    longest = np.zeros(n, dtype=np.int32)
    for j in range(t):
        run = (run + 1) * m[:, j]
        np.maximum(longest, run, out=longest)
    blocks = m[:, 0].astype(np.int32) + (m[:, 1:] & ~m[:, :-1]).sum(1)
    return pd.DataFrame({"gap_frac_missing": frac,
                         "gap_longest_gap": longest / t,
                         "gap_n_blocks": blocks.astype(np.float32)})


# --------------------------------------------------------------------------- imputation
def impute(X, mode="interp"):
    """Per-customer linear interpolation (own row only), then forward/back-fill, then
    per-row winsorising at mean + 3 std of the row. Entirely row-local => leakage-free."""
    Xc = X.astype(np.float32).copy()
    Xc[Xc < 0] = np.nan
    df = pd.DataFrame(Xc.T)
    if mode == "interp":
        df = df.interpolate(axis=0, limit_direction="both")
    elif mode == "zero":                    # ablation: treat missing as zero consumption
        df = df.fillna(0.0)
    A = df.to_numpy().T
    A = np.nan_to_num(A, nan=0.0)          # customers with no reading at all
    mu = A.mean(1, keepdims=True)
    sd = A.std(1, keepdims=True)
    A = np.minimum(A, mu + 3 * sd + 1e-6)
    return A.astype(np.float32)


# --------------------------------------------------------------------------- consumption features
def _slope(M):
    k = np.arange(M.shape[1], dtype=np.float64)
    k = k - k.mean()
    return (M - M.mean(1, keepdims=True)) @ k / (k @ k)


def consumption_features(A, dates):
    """Domain-motivated features from the imputed (N, T) array.
    Groups (used for ablation): stats, trend, weekly, season, fft."""
    n, t = A.shape
    eps = 1e-6
    f = {}
    mean = A.mean(1)
    std = A.std(1)
    # --- stats: level and dispersion
    f["stats_mean"] = mean
    f["stats_std"] = std
    f["stats_cv"] = std / (mean + eps)
    for q in (0, 10, 25, 50, 75, 90, 100):
        f[f"stats_q{q}"] = np.percentile(A, q, axis=1)
    f["stats_peak_to_mean"] = f["stats_q100"] / (mean + eps)
    f["stats_skew"] = np.nan_to_num(stats.skew(A, axis=1))
    f["stats_kurt"] = np.nan_to_num(stats.kurtosis(A, axis=1))
    f["stats_zero_frac"] = (A <= 1e-3).mean(1)
    f["stats_low_frac"] = (A < 0.1 * (mean[:, None] + eps)).mean(1)
    d = np.diff(A, axis=1)
    f["stats_mean_abs_diff"] = np.abs(d).mean(1) / (mean + eps)
    f["stats_std_diff"] = d.std(1) / (std + eps)
    # longest zero run
    z = A <= 1e-3
    run = np.zeros(n, dtype=np.int32)
    zl = np.zeros(n, dtype=np.int32)
    for j in range(t):
        run = (run + 1) * z[:, j]
        np.maximum(zl, run, out=zl)
    f["stats_longest_zero_run"] = zl / t

    # --- trend: monthly means, drop and slope (theft often starts as a step down)
    ym = (dates.year.values - dates.year.values.min()) * 12 + dates.month.values - 1
    uniq = np.unique(ym)
    M = np.stack([A[:, ym == u].mean(1) for u in uniq], axis=1)      # (N, n_months)
    rel = M / (mean[:, None] + eps)
    f["trend_slope"] = _slope(M) / (mean + eps)
    f["trend_month_std"] = rel.std(1)
    f["trend_month_min"] = rel.min(1)
    f["trend_month_max"] = rel.max(1)
    f["trend_last3_vs_first3"] = M[:, -3:].mean(1) / (M[:, :3].mean(1) + eps)
    f["trend_last90_vs_all"] = A[:, -90:].mean(1) / (mean + eps)
    f["trend_max_month_drop"] = (M[:, 1:] / (M[:, :-1] + eps)).min(1)
    f["trend_max_month_jump"] = (M[:, 1:] / (M[:, :-1] + eps)).max(1)

    # --- weekly pattern
    dow = dates.dayofweek.values
    W = np.stack([A[:, dow == k].mean(1) for k in range(7)], axis=1) / (mean[:, None] + eps)
    for k in range(7):
        f[f"weekly_dow{k}"] = W[:, k]
    f["weekly_weekend_ratio"] = W[:, 5:].mean(1) / (W[:, :5].mean(1) + eps)
    f["weekly_std"] = W.std(1)

    # --- seasonality: calendar-month profile
    cm = dates.month.values
    S = np.stack([A[:, cm == k].mean(1) for k in range(1, 13)], axis=1) / (mean[:, None] + eps)
    f["season_strength"] = S.std(1)
    f["season_summer_vs_winter"] = S[:, [5, 6, 7]].mean(1) / (S[:, [11, 0, 1]].mean(1) + eps)
    f["season_peak_month"] = S.argmax(1).astype(np.float32)

    # --- frequency content of the mean-removed series
    Fz = np.abs(np.fft.rfft(A - mean[:, None], axis=1)) ** 2
    tot = Fz.sum(1) + eps
    freqs = np.fft.rfftfreq(t, d=1.0)
    f["fft_low_frac"] = Fz[:, (freqs > 0) & (freqs < 1 / 60)].sum(1) / tot
    f["fft_annual_frac"] = Fz[:, (freqs > 1 / 400) & (freqs < 1 / 300)].sum(1) / tot
    f["fft_weekly_frac"] = Fz[:, (freqs > 1 / 7.5) & (freqs < 1 / 6.5)].sum(1) / tot
    f["fft_high_frac"] = Fz[:, freqs > 1 / 7.5].sum(1) / tot
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()})


def build_features(Xraw, dates, with_gap=True, impute_mode="interp"):
    """Raw array -> (features DataFrame). Gap features are computed on the raw array."""
    A = impute(Xraw, impute_mode)
    F = consumption_features(A, dates)
    if with_gap:
        F = pd.concat([F, gap_features(Xraw)], axis=1)
    return F


def feature_groups(columns):
    g = {}
    for c in columns:
        g.setdefault(c.split("_")[0], []).append(c)
    return g


def series_for_lstm(A):
    """(N, T) imputed -> (N, weeks, 7) log1p series for the sequence model."""
    weeks = A.shape[1] // 7
    return np.log1p(A[:, : weeks * 7]).reshape(len(A), weeks, 7).astype(np.float32)


# --------------------------------------------------------------------------- splits
def tuning_split(y, seed=12345, frac=0.20):
    """Disjoint 'tuning partition' used ONLY for hyper-parameter search; never evaluated on."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    pool, tune = train_test_split(idx, test_size=frac, stratify=y, random_state=seed)
    return np.sort(pool), np.sort(tune)


def eval_split(pool, y, seed):
    """Stratified 60/20/20 train/val/test split of the evaluation pool for one seed."""
    from sklearn.model_selection import train_test_split
    tr, rest = train_test_split(pool, test_size=0.40, stratify=y[pool], random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


if __name__ == "__main__":
    t0 = time.time()
    X, y, dates = load_raw()
    print("raw", X.shape, "theft rate", y.mean().round(4), f"{time.time()-t0:.1f}s")
    t0 = time.time()
    F = build_features(X[:2000], dates)
    print(F.shape, f"{time.time()-t0:.1f}s for 2000 rows")
