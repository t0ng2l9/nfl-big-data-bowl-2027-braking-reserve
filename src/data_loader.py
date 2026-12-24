"""Real-data interface -- to be wired up AFTER downloading Kaggle files.

IMPORTANT / 待核实: the exact 2027 file names, schemas, drill list and
outcome variables are NOT known locally and are NOT asserted here.
Historical Big Data Bowl tracking files used columns such as
gameId/playId/nflId/frameId/x/y/s/a/dis/dir/o, but the 2027 Combine
sensor files may differ. Verify on the official competition data page
before trusting any mapping below; aliases are a starting guess only.

Expected local layout once downloaded (names TBD -- verify):
    data/raw/<official files>.csv      (do not rename until verified)
Then:
    tracking = load_tracking("data/raw/<file>.csv")   # -> canonical schema
    validate(tracking)                                # dt, ranges, nulls
"""
from __future__ import annotations

import pandas as pd

CANONICAL = ["player_id", "rep_id", "drill", "t", "x", "y"]

# Guess-list only. Confirm each against the official data dictionary.
COLUMN_ALIASES = {
    "player_id": ["player_id", "nflId", "playerId", "athlete_id", "gsis_id"],
    "rep_id": ["rep_id", "playId", "trial_id", "attempt", "rep"],
    "drill": ["drill", "event", "test", "playDescription"],
    "t": ["t", "time", "timestamp", "frameId", "frame"],
    "x": ["x", "x_position", "pos_x"],
    "y": ["y", "y_position", "pos_y"],
}


def load_tracking(path, frame_rate_hz: float = 10.0) -> pd.DataFrame:
    """Load a tracking CSV and rename to the canonical schema.

    If `t` comes from a frame index it is converted to seconds using
    `frame_rate_hz` -- verify the real sampling rate in the data
    dictionary; do not assume 10 Hz for every file.
    """
    raw = pd.read_csv(path)
    rename, used_frame_index = {}, False
    for canon, aliases in COLUMN_ALIASES.items():
        hit = next((a for a in aliases if a in raw.columns), None)
        if hit is None:
            if canon == "drill":
                raw["drill"] = "unknown_VERIFY"
                continue
            raise ValueError(
                f"No column found for '{canon}' (tried {aliases}). "
                f"File columns: {list(raw.columns)}. "
                "Check the official data dictionary and extend COLUMN_ALIASES.")
        rename[hit] = canon
        if canon == "t" and hit in ("frameId", "frame"):
            used_frame_index = True
    df = raw.rename(columns=rename)[CANONICAL].copy()
    if used_frame_index:
        df["t"] = (df["t"] - df.groupby(["player_id", "rep_id"])["t"]
                   .transform("min")) / frame_rate_hz
    df["source"] = "REAL_VERIFY_PROVENANCE"
    return df


def validate(df: pd.DataFrame) -> dict:
    """Sanity checks that must pass before any real-data claim is made."""
    report = {"rows": len(df), "players": int(df["player_id"].nunique()),
              "nulls": df[CANONICAL].isna().sum().to_dict()}
    dts = (df.sort_values(["player_id", "rep_id", "t"])
             .groupby(["player_id", "rep_id"])["t"].diff().dropna())
    report["dt_median_s"] = float(dts.median()) if len(dts) else None
    report["dt_p95_s"] = float(dts.quantile(0.95)) if len(dts) else None
    report["x_range"] = [float(df["x"].min()), float(df["x"].max())]
    report["y_range"] = [float(df["y"].min()), float(df["y"].max())]
    # Units check: field coordinates in yards vs metres differ by 0.9144.
    # A 120-unit x-range suggests yards; ~110 suggests metres. Confirm
    # in the data dictionary -- never guess-convert silently.
    report["units_warning"] = (
        "VERIFY units (yards vs metres) in official data dictionary "
        "before interpreting speeds.")
    return report
