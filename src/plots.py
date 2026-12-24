"""Figures. Every synthetic figure is watermarked SYNTHETIC in-title."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .features import kinematics

TAG = "SYNTHETIC DATA - pipeline check only, not an NFL finding"


def fig_trajectories(tracking, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, drill in zip(axes, ["sprint_synthetic", "shuttle_synthetic"]):
        sub = tracking[tracking.drill == drill]
        for (pid, rep), g in list(sub.groupby(["player_id", "rep_id"]))[:12]:
            ax.plot(g.x, g.y, alpha=0.5, lw=1)
        ax.set_title(drill); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(TAG, fontsize=9, color="crimson")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_kinematics(tracking, path):
    g = tracking[(tracking.drill == "shuttle_synthetic")
                 & (tracking.player_id == tracking.player_id.iloc[0])
                 & (tracking.rep_id == 0)].sort_values("t")
    k = kinematics(g.x.to_numpy(), g.y.to_numpy())
    t = g.t.to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for ax, key, lab in zip(axes, ["speed", "accel", "jerk"],
                            ["speed (m/s)", "tangential accel (m/s^2)",
                             "jerk (m/s^3)"]):
        ax.plot(t, k[key]); ax.set_ylabel(lab); ax.axhline(0, color="grey", lw=0.7)
    axes[-1].set_xlabel("t (s)")
    fig.suptitle(f"One shuttle rep: braking trough then second burst\n{TAG}",
                 fontsize=9, color="crimson")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_ablation(results: dict, path):
    labels = list(results); vals = [results[k] for k in labels]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(labels, vals, color=["grey"] + ["steelblue"] * (len(vals) - 1))
    ax.set_xlabel("cross-validated R^2 (synthetic outcome)")
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center")
    ax.set_title(f"Ablation: what adds beyond peak speed?\n{TAG}",
                 fontsize=9, color="crimson")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_forest(table, path):
    t = table.dropna(subset=["partial_r_given_peak_speed"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(t))
    ax.errorbar(t.pearson_r, y,
                xerr=[t.pearson_r - t.ci95_lo, t.ci95_hi - t.pearson_r],
                fmt="o", label="raw r (95% bootstrap CI)")
    ax.plot(t.partial_r_given_peak_speed, y, "s", color="darkorange",
            label="partial r | peak speed")
    ax.set_yticks(y, t.feature); ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("correlation with synthetic game outcome"); ax.legend(fontsize=8)
    ax.set_title(f"Raw vs peak-speed-adjusted association\n{TAG}",
                 fontsize=9, color="crimson")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
