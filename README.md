# NFL Big Data Bowl 2027 — Braking, Cutting, and Fading

**Question:** Combine drills are closed-loop and predictable; NFL plays
are reactive. So what actually transfers from 10 Hz Combine movement
sensing to game performance — peak speed, or the less obvious ability
to *brake, keep speed through a cut, and repeat explosive efforts
without fading*?

**Status: scaffold + validated pipeline. NO real data yet.** Every
number and figure currently in `outputs/` comes from a synthetic
generator with planted ground truth and is labelled SYNTHETIC. Nothing
here is a finding about football until the official data is downloaded
and run through the same code.

## Competition facts (verify on official page before submitting)
- URL: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027
- Prize pool: $100,000 (Open / University tracks $45k each: finalists
  3×$10k + runners-up 3×$5k; Grand Prize $10k) — as briefed, 待核.
- Deadline: **2027-01-06 23:59 UTC (working assumption — 待核以官方为准)**.
- Eligibility as briefed: 18+; China not in the excluded list (Crimea /
  DNR / LNR / Cuba / Iran / North Korea); entrant is an undergraduate,
  so **University Track** — confirm track paperwork on the official page.

## Hypothesis (to test on real data, not yet tested)
1. **Braking reserve** — peak deceleration / braking impulse in
   shuttle-type drills predicts game separation / yards-after-catch
   type outcomes *beyond* peak speed, because games reward arriving
   under control, not arriving fastest.
2. **COD retention + regain** — speed kept through a cut, not drill
   completion time, is the transferable quantity.
3. **Explosiveness decay** — the slope of peak acceleration across
   repeated reps (what a best-rep leaderboard hides) predicts
   late-game / high-snap performance better than the best rep.

The decisive test is incremental value over peak speed: partial
correlations, ablation CV R², and a permutation test on the extra
feature block (`src/stats_model.py`). A feature that merely proxies
speed is explicitly not counted as a finding.

## Run it
```bash
pip install -r requirements.txt   # numpy/pandas/scipy/matplotlib only
python3 -m unittest discover -s tests -v
python3 run_pipeline.py           # synthetic validation, ~15 s
```
Outputs: `outputs/player_features.csv`, `rep_features.csv`,
`feature_table.csv`, `ablation.json`, `fig1–fig4*.png`
(all synthetic figures are watermarked in-title).

## Layout
| Path | What |
|---|---|
| `src/features.py` | 10 Hz kinematics: smoothed derivatives, peak speed/accel, braking, jerk economy, COD retention, speed regain, explosiveness decay. Drill-agnostic rep typing (cut vs straight by heading rate). |
| `src/stats_model.py` | Ridge + K-fold CV, bootstrap CIs, partial correlation, BH-FDR, permutation test for incremental R². No sklearn dependency. |
| `src/synthetic.py` | **Synthetic-only** generator with known latent traits; validates recovery, proves nothing about the NFL. |
| `src/data_loader.py` | Real-data interface: column-alias mapping + validation (dt, units warning). Exact 2027 file names/schemas are **待核实** — see `data/README.md`. |
| `src/plots.py` | Figures (synthetic watermark until real data lands). |
| `WRITEUP.md` | Kaggle writeup draft (English), with `[REAL DATA REQUIRED]` placeholders. |
| `SCORE.md` | Builder self-score at winning standard + next steps. |

## Known weaknesses (found by the synthetic check, before real data)
- COD retention / speed-regain recover their planted latent trait only
  modestly (r≈0.45 / weak) — cut-event detection and trough timing
  need work on real drill geometry.
- Braking features are partly confounded with acceleration capacity;
  partial correlations given peak speed are the honest readout.
- Synthetic trait couplings (e.g. braking↔accel) are invented; real
  couplings will differ. Do not quote synthetic effect sizes.

## Disclosure
AI-assisted build (code, draft text, synthetic validation), to be
disclosed in the Kaggle writeup per competition rules. No real NFL
data has been accessed, downloaded, or analysed yet.
