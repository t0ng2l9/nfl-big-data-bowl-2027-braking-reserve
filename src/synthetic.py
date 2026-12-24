"""SYNTHETIC data generator -- pipeline validation ONLY.

No real NFL / Combine data is used anywhere in this repository yet.
This module invents players with known latent traits so we can verify
that the feature + statistics pipeline *recovers* a planted signal and
does not hallucinate one under permutation. Any number produced from
this generator is a statement about the code, never about football.

Planted ground truth (chosen to encode the hypothesis under test, so
recovery is a code check, not evidence for the hypothesis):
    game_outcome ~ 0.25*z(peak_speed) + 0.55*z(braking)
                 + 0.65*z(cod_retention) + 0.45*z(fatigue_resistance)
                 + noise
i.e. peak speed alone is deliberately *not* the whole story.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DT = 0.1  # 10 Hz


def _path(waypoints, speed_profile_t, speed_profile_v, rng, noise=0.02):
    """Walk a polyline at a given speed(t); return sampled x, y, t."""
    wp = np.asarray(waypoints, float)
    seg = np.diff(wp, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    total = cum[-1]
    dist = np.cumsum(speed_profile_v) * DT
    dist = np.minimum(dist, total)
    # Stop shortly after reaching the end.
    keep = np.argmax(dist >= total - 1e-9) + 3 if np.any(dist >= total - 1e-9) \
        else len(dist)
    dist = dist[:max(keep, 10)]
    x = np.interp(dist, cum, wp[:, 0]) + rng.normal(0, noise, len(dist))
    y = np.interp(dist, cum, wp[:, 1]) + rng.normal(0, noise, len(dist))
    return x, y, np.arange(len(dist)) * DT


def _speed_curve(duration, peak, accel_rate, brake_to=None, brake_at=None):
    t = np.arange(0, duration, DT)
    v = peak * (1 - np.exp(-accel_rate * t / max(peak, 1e-6) * 3))
    if brake_at is not None and brake_to is not None:
        m = t > brake_at
        v[m] = brake_to + (v[m] - brake_to) * np.exp(-(t[m] - brake_at) * 2.5)
    return t, np.maximum(v, 0.05)


def _shuttle(pk, acc, retention, braking_z, rng, duration=5.0):
    """Time-aligned brake -> cut -> re-accelerate trajectory.

    Heading rotates ~165 degrees across the cut while speed troughs at
    pk * (0.25 + 0.55*retention); braking_z sets how fast speed can be
    shed (peak deceleration), retention sets how much is kept. Keeping
    these as separate knobs is what lets the pipeline test whether the
    features separate braking from COD retention.
    """
    t = np.arange(0, duration, DT)
    floor = pk * (0.25 + 0.55 * retention)
    brake_rate = np.clip(1.6 + 0.7 * braking_z, 0.5, 4.0)
    v = np.empty_like(t); v[0] = 0.1
    for i in range(1, len(t)):
        if t[i] < 1.4:        # accelerate out
            dv = acc * (1 - v[i - 1] / pk) * 2.2
        elif t[i] < 2.2:      # brake into the cut
            dv = -brake_rate * (v[i - 1] - floor)
        else:                 # second burst
            dv = acc * (1 - v[i - 1] / pk) * 2.2
        v[i] = max(0.05, v[i - 1] + dv * DT)
    theta = np.pi * 0.92 / (1 + np.exp(-(t - 2.2) / 0.12))
    x = np.cumsum(v * np.cos(theta)) * DT + rng.normal(0, 0.02, len(t))
    y = np.cumsum(v * np.sin(theta)) * DT + rng.normal(0, 0.02, len(t))
    return x, y, t


def generate(n_players: int = 240, reps: int = 6, seed: int = 42):
    """Return (tracking_df, players_df) with planted latent traits."""
    rng = np.random.default_rng(seed)
    peak_speed = rng.normal(9.2, 0.55, n_players)          # m/s
    braking = rng.normal(0, 1, n_players)                  # latent z
    cod = rng.normal(0, 1, n_players)                      # latent z
    fatigue_res = rng.normal(0, 1, n_players)              # latent z
    # Mild trait correlation, as in real athletes (speed helps braking).
    braking = 0.3 * (peak_speed - 9.2) / 0.55 + np.sqrt(1 - 0.09) * braking

    def z(v):
        return (v - v.mean()) / v.std()

    outcome = (0.25 * z(peak_speed) + 0.55 * z(braking) + 0.65 * z(cod)
               + 0.45 * z(fatigue_res) + rng.normal(0, 0.7, n_players))

    rows = []
    for i in range(n_players):
        retention = np.clip(0.55 + 0.13 * cod[i], 0.2, 0.92)   # speed kept in cut
        for r in range(reps):
            # Explosiveness decays across reps; resistant players decay less.
            decay = np.exp(-r * np.clip(0.045 - 0.03 * fatigue_res[i], 0.002, 0.12))
            pk = peak_speed[i] * (0.97 + 0.03 * rng.random()) * (0.92 + 0.08 * decay)
            acc = (2.6 + 0.5 * braking[i]) * decay
            if r % 2 == 0:  # shuttle-like: out, brake, cut, second burst
                x, y, tt = _shuttle(pk, max(acc, 0.6), retention,
                                    braking[i], rng)
                drill = "shuttle_synthetic"
            else:           # straight sprint (40-yard-dash-like)
                t, v = _speed_curve(5.0, pk, max(acc, 0.6))
                x, y, tt = _path([(0, 0), (36.6, 0)], t, v, rng)
                drill = "sprint_synthetic"
            rows.append(pd.DataFrame({
                "player_id": i, "rep_id": r, "drill": drill,
                "t": tt, "x": x, "y": y, "source": "SYNTHETIC"}))
    tracking = pd.concat(rows, ignore_index=True)
    players = pd.DataFrame({
        "player_id": np.arange(n_players),
        "game_outcome_synthetic": outcome,
        "latent_peak_speed": peak_speed, "latent_braking": braking,
        "latent_cod": cod, "latent_fatigue_resistance": fatigue_res,
        "source": "SYNTHETIC"})
    return tracking, players
