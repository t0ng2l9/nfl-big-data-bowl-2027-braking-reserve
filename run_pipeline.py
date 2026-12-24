#!/usr/bin/env python3
"""End-to-end pipeline on SYNTHETIC data (validation only).

Usage:  python3 run_pipeline.py [--players 240] [--seed 42]
Outputs in outputs/: player_features.csv, feature_table.csv,
ablation.json, fig1..fig4 PNGs.  Swap `generate()` for
data_loader.load_tracking(<official file>) once real data is
downloaded and its schema verified -- everything downstream is shared.
"""
import argparse, json
from pathlib import Path

import numpy as np

from src import plots
from src.features import player_features
from src.stats_model import cv_r2, feature_table, permutation_incremental_r2
from src.synthetic import generate

OUT = Path(__file__).parent / "outputs"
FEATURES = ["peak_speed", "peak_accel", "peak_decel", "braking_impulse",
             "jerk_economy", "cod_retention", "speed_regain_1s",
             "explosiveness_decay", "late_early_ratio", "time_to_90pct_peak"]
SETS = {
    "peak_speed_only": ["peak_speed"],
    "+ braking": ["peak_speed", "peak_decel", "braking_impulse"],
    "+ COD/second burst": ["peak_speed", "peak_decel", "braking_impulse",
                           "cod_retention", "speed_regain_1s"],
    "+ decay/jerk (full)": FEATURES,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=240)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    tracking, players = generate(args.players, seed=args.seed)
    feats, reps = player_features(tracking)
    df = feats.merge(players, on="player_id").dropna(subset=FEATURES)
    y = df["game_outcome_synthetic"].to_numpy()

    table = feature_table(df, FEATURES, "game_outcome_synthetic")
    ablation = {name: cv_r2(df[cols].to_numpy(), y)[0]
                for name, cols in SETS.items()}
    extra = [c for c in FEATURES if c != "peak_speed"]
    perm = permutation_incremental_r2(df[["peak_speed"]].to_numpy(),
                                      df[extra].to_numpy(), y)

    df.to_csv(OUT / "player_features.csv", index=False)
    reps.to_csv(OUT / "rep_features.csv", index=False)
    table.to_csv(OUT / "feature_table.csv", index=False)
    summary = {"data": "SYNTHETIC - pipeline validation only",
               "n_players": int(len(df)), "ablation_cv_r2": ablation,
               "permutation_test_extra_beyond_peak_speed": perm}
    (OUT / "ablation.json").write_text(json.dumps(summary, indent=2))

    plots.fig_trajectories(tracking, OUT / "fig1_trajectories.png")
    plots.fig_kinematics(tracking, OUT / "fig2_kinematics.png")
    plots.fig_ablation(ablation, OUT / "fig3_ablation.png")
    plots.fig_forest(table, OUT / "fig4_forest.png")

    print(json.dumps(summary, indent=2))
    print("\n", table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
