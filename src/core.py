"""Models, metrics, cost-based threshold selection and robustness perturbations."""
import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_fscore_support,
                             confusion_matrix)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import xgboost as xgb

# ----------------------------------------------------------------------------- cost model
# Assumed unit costs (stated in the report): one on-site inspection of an honest customer = 1 unit;
# one undetected thief = 10 units of lost revenue + later recovery cost. Sensitivity: ratios 5, 20.
C_FP = 1.0
C_FN = 10.0
RATIOS = (5, 10, 20)


def cost_per_customer(y, pred, c_fp=C_FP, c_fn=C_FN):
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return (c_fp * fp + c_fn * fn) / len(y)


def trivial_costs(y, c_fp=C_FP, c_fn=C_FN):
    n = len(y)
    return {"inspect_none": c_fn * y.sum() / n, "inspect_all": c_fp * (1 - y).sum() / n}


def best_threshold(score, y, c_fp=C_FP, c_fn=C_FN, mode="cost"):
    """Threshold minimising expected cost (or maximising F1) on VALIDATION data only."""
    order = np.argsort(-score)
    s = score[order]
    yy = y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    fn = yy.sum() - tp
    if mode == "cost":
        obj = c_fp * fp + c_fn * fn
        k = int(np.argmin(obj))
        # also consider inspecting nobody
        if c_fn * yy.sum() < obj[k]:
            return float(s[0] + 1e-9)
    else:
        obj = -(2 * tp / (2 * tp + fp + fn + 1e-12))
        k = int(np.argmin(obj))
    # midpoint between the k-th and (k+1)-th score so that ties are handled consistently
    nxt = s[k + 1] if k + 1 < len(s) else s[k] - 1e-9
    return float((s[k] + nxt) / 2)


def evaluate(y, score, thr_cost, thr_f1, thr_val_by_ratio=None):
    """All metrics for one set of test scores. Thresholds come from validation data."""
    out = {"roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score)}
    for tag, thr in (("cost", thr_cost), ("f1", thr_f1)):
        pred = (score >= thr).astype(int)
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        out.update({f"precision_{tag}": p, f"recall_{tag}": r, f"f1_{tag}": f})
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out.update({f"tp_{tag}": tp, f"fp_{tag}": fp, f"fn_{tag}": fn, f"tn_{tag}": tn})
    pred = (score >= thr_cost).astype(int)
    out["cost"] = cost_per_customer(y, pred)
    out["flag_rate"] = pred.mean()
    tc = trivial_costs(y)
    out["cost_trivial_best"] = min(tc.values())
    out["cost_saving_pct"] = 100 * (1 - out["cost"] / out["cost_trivial_best"])
    if thr_val_by_ratio:
        for rr, thr in thr_val_by_ratio.items():
            out[f"cost_r{rr}"] = cost_per_customer(y, (score >= thr).astype(int), 1.0, float(rr))
            out[f"cost_trivial_r{rr}"] = min(trivial_costs(y, 1.0, float(rr)).values())
    return out


# ----------------------------------------------------------------------------- tabular models
class TabModel:
    """Thin wrapper: fit(Xtr,ytr,Xva,yva) / score(X); records training time and model size."""

    def __init__(self, kind, params=None, seed=0, smote=False):
        self.kind, self.params, self.seed, self.smote = kind, dict(params or {}), seed, smote
        self.train_time = None

    def fit(self, Xtr, ytr, Xva=None, yva=None):
        t0 = time.time()
        p = dict(self.params)
        if self.smote:                       # resample TRAINING data only (leakage-free)
            from imblearn.over_sampling import SMOTE
            sc = StandardScaler().fit(Xtr)
            Xs, ys = SMOTE(random_state=self.seed, k_neighbors=5).fit_resample(sc.transform(Xtr), ytr)
            Xtr, ytr = sc.inverse_transform(Xs), ys
        if self.kind == "lr":
            self.m = Pipeline([("sc", StandardScaler()),
                               ("clf", LogisticRegression(class_weight="balanced", max_iter=3000,
                                                          C=p.get("C", 1.0), random_state=self.seed))])
            self.m.fit(Xtr, ytr)
        elif self.kind == "svm":
            self.m = Pipeline([("sc", StandardScaler()),
                               ("clf", SVC(kernel="rbf", C=p.get("C", 1.0), gamma=p.get("gamma", "scale"),
                                           class_weight="balanced", random_state=self.seed,
                                           cache_size=1000))])
            self.m.fit(Xtr, ytr)
        elif self.kind == "xgb":
            n_est = p.pop("n_estimators", 600)
            self.m = xgb.XGBClassifier(n_estimators=n_est, tree_method="hist", eval_metric="aucpr",
                                       early_stopping_rounds=30 if Xva is not None else None,
                                       random_state=self.seed, n_jobs=2, verbosity=0, **p)
            if Xva is not None:
                self.m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            else:
                self.m.fit(Xtr, ytr)
        self.train_time = time.time() - t0
        return self

    def score(self, X):
        if self.kind == "svm":
            return self.m.decision_function(X)
        return self.m.predict_proba(X)[:, 1]

    def size_kb(self, path):
        import joblib
        joblib.dump(self.m, path, compress=3)
        return os.path.getsize(path) / 1024


# ----------------------------------------------------------------------------- sequence model
def make_lstm(hidden=64, layers=1, dropout=0.2):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(7, hidden, num_layers=layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.head(self.drop(o[:, -1])).squeeze(-1)
    return Net()


class LSTMModel:
    """Weekly-folded LSTM: each customer = (147 weeks x 7 days) log1p series, standardised with TRAIN stats."""

    def __init__(self, params=None, seed=0, max_epochs=15, patience=4, batch=256):
        self.params = dict(params or {})
        self.seed, self.max_epochs, self.patience, self.batch = seed, max_epochs, patience, batch
        self.train_time = None

    def _prep(self, S):
        return ((S - self.mu) / self.sd).astype(np.float32)

    def fit(self, Str, ytr, Sva, yva):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.set_num_threads(2)
        t0 = time.time()
        self.mu = Str.mean()
        self.sd = Str.std() + 1e-6
        Xtr, Xva = torch.tensor(self._prep(Str)), torch.tensor(self._prep(Sva))
        ytr_t = torch.tensor(ytr, dtype=torch.float32)
        self.net = make_lstm(self.params.get("hidden", 64))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.params.get("lr", 2e-3))
        pw = torch.tensor((1 - ytr).sum() / max(ytr.sum(), 1) ** 1.0 * 0.5)   # moderate positive weighting
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        best, best_state, bad = -1, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.max_epochs):
            self.net.train()
            perm = torch.randperm(len(Xtr), generator=g)
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                loss = lossf(self.net(Xtr[b]), ytr_t[b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            s = self._score_t(Xva)
            ap = average_precision_score(yva, s)
            if ap > best:
                best, bad = ap, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.epochs_run = ep + 1
        self.train_time = time.time() - t0
        return self

    def _score_t(self, X):
        import torch
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                out.append(torch.sigmoid(self.net(X[i:i + 1024])).numpy())
        return np.concatenate(out)

    def score(self, S):
        import torch
        return self._score_t(torch.tensor(self._prep(S)))

    def size_kb(self, path):
        import torch
        torch.save(self.net.state_dict(), path)
        return os.path.getsize(path) / 1024


# ----------------------------------------------------------------------------- robustness
def perturb(Xraw, kind, level, seed):
    """Perturb RAW test readings (before imputation). Returns a new array."""
    rng = np.random.default_rng(seed)
    X = Xraw.copy()
    n, t = X.shape
    if kind == "noise":                    # multiplicative gaussian measurement noise
        X = X * (1 + rng.normal(0, level, X.shape)).astype(np.float32)
        X[X < 0] = 0
    elif kind == "random_missing":         # extra isolated missing days
        X[rng.random(X.shape) < level] = np.nan
    elif kind == "outage":                 # 3 extra contiguous meter outages of `level` days per customer
        for _ in range(3):
            st = rng.integers(0, t - int(level), n)
            for i in range(n):
                X[i, st[i]:st[i] + int(level)] = np.nan
    elif kind == "level_shift":            # distribution shift: all consumption scaled
        X = X * np.float32(level)
    return X
