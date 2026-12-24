# Braking, Cutting, and Fading: What 10 Hz Combine Sensing Can (and Cannot) Say About Game Performance

*Kaggle Writeup draft — NFL Big Data Bowl 2027, University Track.
Sections marked `[REAL DATA REQUIRED]` must be filled from the official
competition data before submission. No result in this draft is based
on real NFL data yet.*

## Summary
Combine leaderboards report best reps: the fastest 40, the quickest
shuttle. But a game rep is rarely a best rep — it is a reactive rep,
usually the 40th of the day, and it usually ends with a brake and a
cut rather than a finish line. This entry asks whether three
quantities that best-rep leaderboards hide — **braking reserve**,
**speed retained through a change of direction**, and
**explosiveness decay across repeated efforts** — predict game
performance *beyond* peak speed, using identical 10 Hz kinematic
features computed on Combine drills and on game plays.

## Why peak speed is the wrong null to beat casually
Peak speed correlates with almost every athletic quality, so a raw
correlation between any drill metric and a game outcome is close to
uninformative. Every claim in this entry is therefore framed as
incremental value over peak speed: partial correlations controlling
for peak speed, cross-validated ablation (peak-speed-only vs
+braking vs +COD vs +decay), and a permutation test on the added
feature block. If braking/COD/decay add nothing once speed is known,
that null result is the finding, and we will report it as such.

## Features (identical code for drills and plays)
From smoothed (Savitzky–Golay) 10 Hz positions we derive speed,
tangential acceleration, jerk, and heading rate, then per rep:
peak speed, time to 90% of peak, peak acceleration, peak deceleration,
braking impulse (speed shed while decelerating), jerk economy
(RMS jerk per unit peak acceleration), COD retention (trough speed
through the fastest heading change ÷ pre-cut speed), speed regain
1 s after the trough, and — across ordered reps — explosiveness
decay (normalised slope of peak acceleration) and late/early ratio.
Reps are typed as cut vs straight by observed heading rate, not by
drill name, so the features do not depend on schema labels.
`[REAL DATA REQUIRED: confirm sampling rate, units, drill list, and
athlete-to-player ID linkage from the official data dictionary;
report validation checks (dt distribution, coordinate ranges, nulls).]`

## Analysis plan
1. Link Combine athletes to game tracking; define game outcomes
   `[REAL DATA REQUIRED: choose from provided variables, e.g.
   separation / yards after catch / play success — pre-commit before
   looking at associations]`.
2. Player-level feature table; report raw and peak-speed-adjusted
   associations with bootstrap 95% CIs and Benjamini–Hochberg FDR.
3. Ablation CV R² and permutation test for incremental value.
4. Robustness: position subgroups, snap-count / late-game splits for
   the decay hypothesis, sensitivity to smoothing window, and a
   negative control (features shuffled across players must show no
   incremental value).

## Results
`[REAL DATA REQUIRED — intentionally empty. Do not submit with
synthetic numbers in this section.]`

## Limitations
- Combine drills are pre-planned; game cuts are reactive. Transfer is
  a hypothesis, not an assumption, and effect sizes may be small.
- 10 Hz sampling limits jerk/deceleration fidelity; smoothing choices
  trade bias against noise and are sensitivity-checked.
- Selection: Combine invitees are already elite and range-restricted,
  which attenuates correlations.
- Confounding by position, scheme, opponent, and snap context must be
  handled before any causal language is used. This entry makes
  predictive claims only.

## Appendix: pipeline validation on synthetic data (not a finding)
Before touching real data we validated the code on a synthetic
generator with planted latent traits (peak speed, braking, COD,
fatigue resistance; n=240 invented players). The pipeline recovers
peak speed (r≈0.85 vs planted trait) and explosiveness decay
(r≈0.82) well, COD retention only modestly (r≈0.45), and shows the
expected pattern that extra features add cross-validated R² beyond
peak speed when — and only when — such signal is planted
(permutation p≈0.005 on synthetic data). These numbers describe the
code, not football, and the modest COD recovery is why cut-event
detection is first on the real-data fix list. All synthetic figures
are watermarked as such.

## Disclosure
This entry was built with AI assistance (code generation, draft
text, synthetic-data validation) under the entrant's direction, in
line with the competition's AI-use disclosure requirements
`[verify exact disclosure wording on the official rules page]`.
No real competition data had been accessed at the time of this draft.
