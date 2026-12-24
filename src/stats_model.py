"""Statistics: does braking / COD / decay add anything beyond peak speed?

That incremental-value question -- not raw correlation -- is the whole
analysis. Peak speed correlates with almost everything athletic, so a
feature that merely proxies speed is not a finding.

Implemented with numpy/scipy only (no sklearn dependency): ridge
regression with in-fold standardisation, K-fold CV, bootstrap CIs,
partial correlation, Benjamini-Hochberg FDR, permutation test for
incremental R^2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def ridge_fit(X, y, lam=1.0):
    X = np.asarray(X, float); y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    beta = np.linalg.solve(Xs.T @ Xs + lam * np.eye(X.shape[1]),
                           Xs.T @ (y - y.mean()))
    return {"mu": mu, "sd": sd, "beta": beta, "y_mean": y.mean()}


def ridge_predict(model, X):
    Xs = (np.asarray(X, float) - model["mu"]) / model["sd"]
    return model["y_mean"] + Xs @ model["beta"]


def cv_r2(X, y, k=5, lam=1.0, seed=0):
    X = np.asarray(X, float); y = np.asarray(y, float)
    idx = np.random.default_rng(seed).permutation(len(y))
    pred = np.zeros_like(y, dtype=float)
    for fold in np.array_split(idx, k):
        tr = np.setdiff1d(idx, fold)
        pred[fold] = ridge_predict(ridge_fit(X[tr], y[tr], lam), X[fold])
    ss = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(ss), pred


def bootstrap_corr_ci(x, y, n_boot=2000, seed=0):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if x[i].std() > 0 and y[i].std() > 0:
            rs.append(np.corrcoef(x[i], y[i])[0, 1])
    return float(np.corrcoef(x, y)[0, 1]), \
        float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def partial_corr(x, y, controls):
    """Correlation of x and y after linearly removing `controls` from both."""
    def resid(v, C):
        C1 = np.column_stack([np.ones(len(v)), C])
        beta, *_ = np.linalg.lstsq(C1, v, rcond=None)
        return v - C1 @ beta
    C = np.asarray(controls, float)
    if C.ndim == 1:
        C = C[:, None]
    rx, ry = resid(np.asarray(x, float), C), resid(np.asarray(y, float), C)
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = len(rx) - C.shape[1] - 2
    t = r * np.sqrt(df / max(1e-12, 1 - r ** 2))
    return r, float(2 * stats.t.sf(abs(t), df))


def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q[order] = np.minimum(ranked, 1.0)
    return q


def permutation_incremental_r2(X_base, X_extra, y, n_perm=200, seed=0):
    """Permute the extra block jointly; null = extra features add nothing."""
    X_base = np.asarray(X_base, float); X_extra = np.asarray(X_extra, float)
    y = np.asarray(y, float)
    base, _ = cv_r2(X_base, y, seed=seed)
    full, _ = cv_r2(np.hstack([X_base, X_extra]), y, seed=seed)
    rng = np.random.default_rng(seed + 1)
    null = []
    for _ in range(n_perm):
        Xp = X_extra[rng.permutation(len(y))]
        r2, _ = cv_r2(np.hstack([X_base, Xp]), y, seed=seed)
        null.append(r2 - base)
    obs = full - base
    p = (1 + np.sum(np.asarray(null) >= obs)) / (n_perm + 1)
    return {"base_cv_r2": base, "full_cv_r2": full,
            "incremental_cv_r2": obs, "permutation_p": float(p)}


def feature_table(df: pd.DataFrame, features, outcome, control="peak_speed"):
    rows = []
    for f in features:
        sub = df[list(dict.fromkeys([f, outcome, control]))].dropna()
        r, lo, hi = bootstrap_corr_ci(sub[f], sub[outcome])
        pr, pp = (partial_corr(sub[f], sub[outcome], sub[[control]].to_numpy())
                  if f != control else (np.nan, np.nan))
        rows.append({"feature": f, "n": len(sub), "pearson_r": r,
                     "ci95_lo": lo, "ci95_hi": hi,
                     "partial_r_given_peak_speed": pr, "partial_p": pp})
    out = pd.DataFrame(rows)
    mask = out["partial_p"].notna()
    out.loc[mask, "partial_q_bh"] = bh_fdr(out.loc[mask, "partial_p"])
    return out.sort_values("pearson_r", key=abs, ascending=False)
