"""Interpretable 10 Hz kinematic features from (x, y) tracking.

Design principle: every feature must be explainable to a coach in one
sentence and computable identically on Combine drills and on game plays,
so a drill-to-game transfer claim is a comparison of like with like.

Input contract (one row per frame):
    player_id, rep_id, drill, t (seconds), x (m), y (m)
Optional columns are ignored. Positions are smoothed before
differentiation because differentiating raw 10 Hz positions twice
(acceleration) and three times (jerk) amplifies sensor noise badly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

FS = 10.0  # Hz, per competition theme; loader validates real dt separately


def _smooth(v: np.ndarray, window: int = 7) -> np.ndarray:
    n = len(v)
    if n < 5:
        return v.astype(float)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < 5:
        return v.astype(float)
    return savgol_filter(v.astype(float), w, 2, mode="interp")


def kinematics(x: np.ndarray, y: np.ndarray, dt: float = 1.0 / FS) -> dict:
    """Speed / tangential accel / jerk / heading from smoothed positions."""
    xs, ys = _smooth(x), _smooth(y)
    vx, vy = np.gradient(xs, dt), np.gradient(ys, dt)
    speed = np.hypot(vx, vy)
    accel = np.gradient(_smooth(speed), dt)          # tangential accel
    jerk = np.gradient(_smooth(accel), dt)
    heading = np.unwrap(np.arctan2(vy, vx))
    # Heading is meaningless at near-zero speed; mask it there.
    heading_rate = np.gradient(heading, dt)
    heading_rate = np.where(speed > 1.0, heading_rate, 0.0)
    return dict(x=xs, y=ys, vx=vx, vy=vy, speed=speed, accel=accel,
                jerk=jerk, heading=heading, heading_rate=heading_rate)


def rep_features(x: np.ndarray, y: np.ndarray, dt: float = 1.0 / FS) -> dict:
    """One drill rep / one play -> interpretable feature dict."""
    k = kinematics(np.asarray(x, float), np.asarray(y, float), dt)
    s, a, j, hr = k["speed"], k["accel"], k["jerk"], k["heading_rate"]
    n = len(s)
    peak_speed = float(np.max(s)) if n else 0.0
    # Time to 90% of peak speed (first crossing).
    idx90 = np.argmax(s >= 0.9 * peak_speed) if peak_speed > 0 else 0
    # Braking: strongest deceleration and braking impulse (speed shed).
    decel = np.minimum(a, 0.0)
    braking_impulse = float(-np.sum(decel) * dt)
    # Change of direction: frame of fastest heading change while moving.
    cut = int(np.argmax(np.abs(hr))) if n else 0
    w = max(1, int(round(0.5 / dt)))                  # +/-0.5 s window
    before = s[max(0, cut - 2 * w):cut + 1]
    around = s[max(0, cut - w):min(n, cut + w + 1)]
    after = s[cut:min(n, cut + 2 * w + 1)]
    v_before = float(np.max(before)) if len(before) else 0.0
    v_min_cut = float(np.min(around)) if len(around) else 0.0
    # Speed retained through the cut: 1 = no slowdown, 0 = full stop.
    cod_retention = v_min_cut / v_before if v_before > 0.5 else np.nan
    # "Second burst": re-acceleration slope in the 1 s after the cut trough.
    trough = max(0, cut - w) + (int(np.argmin(around)) if len(around) else 0)
    post = s[trough:min(n, trough + int(round(1.0 / dt)) + 1)]
    second_burst = float((post[-1] - post[0]) / max(dt, (len(post) - 1) * dt)) \
        if len(post) > 1 else 0.0
    peak_accel = float(np.max(a)) if n else 0.0
    return {
        "peak_speed": peak_speed,
        "mean_speed": float(np.mean(s)) if n else 0.0,
        "time_to_90pct_peak": float(idx90 * dt),
        "peak_accel": peak_accel,
        "peak_decel": float(np.min(a)) if n else 0.0,   # most negative
        "braking_impulse": braking_impulse,
        "rms_jerk": float(np.sqrt(np.mean(j ** 2))) if n else 0.0,
        # Jerk economy: smoothness per unit of explosiveness (lower=smoother).
        "jerk_economy": float(np.sqrt(np.mean(j ** 2)) / peak_accel)
        if peak_accel > 0.1 else np.nan,
        "max_heading_rate": float(np.max(np.abs(hr))) if n else 0.0,
        "cod_retention": float(cod_retention) if cod_retention == cod_retention else np.nan,
        "second_burst": second_burst,
        # Fraction of pre-cut speed regained 1 s after the trough.
        # (Raw re-accel slope is ceiling-confounded: players who kept
        # more speed through the cut have less left to regain.)
        "speed_regain_1s": float(post[-1] / v_before)
        if len(post) and v_before > 0.5 else np.nan,
        "distance": float(np.sum(s) * dt),
        "duration": float((n - 1) * dt) if n else 0.0,
    }


def player_features(tracking: pd.DataFrame, dt: float = 1.0 / FS) -> pd.DataFrame:
    """Aggregate reps to one row per player, incl. explosiveness decay.

    Decay = slope of peak accel across ordered reps, normalised by the
    player's mean peak accel (fraction lost per rep). This is the
    repeated-effort signal a single best-rep Combine number hides.
    """
    rows = []
    for (pid, rep), g in tracking.sort_values("t").groupby(["player_id", "rep_id"]):
        f = rep_features(g["x"].to_numpy(), g["y"].to_numpy(), dt)
        f.update(player_id=pid, rep_id=rep,
                 drill=g["drill"].iloc[0] if "drill" in g else "unknown")
        rows.append(f)
    reps = pd.DataFrame(rows)
    out = []
    for pid, g in reps.groupby("player_id"):
        g = g.sort_values("rep_id")
        row = {"player_id": pid, "n_reps": len(g)}
        # Drill-agnostic rep typing: braking/COD features only mean
        # something on reps where a cut actually happened, and peak
        # speed only on (near-)straight reps. Averaging across drill
        # types would dilute both. Thresholds are in physical units
        # (rad/s) so they transfer across drill names/schemas.
        cut = g[g["max_heading_rate"] > 0.8]
        straight = g[g["max_heading_rate"] <= 0.8]
        src = {"peak_speed": straight if len(straight) else g,
               "time_to_90pct_peak": straight if len(straight) else g,
               "peak_decel": cut if len(cut) else g,
               "braking_impulse": cut if len(cut) else g,
               "cod_retention": cut if len(cut) else g,
               "second_burst": cut if len(cut) else g,
               "speed_regain_1s": cut if len(cut) else g}
        for c in ["peak_speed", "peak_accel", "peak_decel", "braking_impulse",
                  "jerk_economy", "cod_retention", "second_burst", "speed_regain_1s",
                  "time_to_90pct_peak", "max_heading_rate"]:
            row[c] = float(src.get(c, g)[c].mean())
        row["n_cut_reps"] = int(len(cut))
        # Best-rep (what a Combine leaderboard reports) vs mean.
        row["best_peak_speed"] = float(g["peak_speed"].max())
        if len(g) >= 3 and g["peak_accel"].mean() > 0:
            slope = np.polyfit(np.arange(len(g)), g["peak_accel"], 1)[0]
            row["explosiveness_decay"] = float(slope / g["peak_accel"].mean())
            half = max(1, len(g) // 2)
            row["late_early_ratio"] = float(
                g["peak_accel"].iloc[-half:].mean()
                / g["peak_accel"].iloc[:half].mean())
        else:
            row["explosiveness_decay"] = np.nan
            row["late_early_ratio"] = np.nan
        out.append(row)
    return pd.DataFrame(out), reps
