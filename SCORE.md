# Builder self-score — NFL Big Data Bowl 2027 (round 1, scaffold)

**41 / 100** (builder self-score, judged at winning standard; not an
independent review, not an official score). In its current state this
is **not submittable as a competitive entry**: it has a validated
pipeline and a sharp question, but zero real-data evidence.

| Dimension | Score | Deduction reasons |
|---|---:|---|
| Research question & novelty | 13/20 | Braking/COD-retention/decay-vs-best-rep framing is genuinely non-obvious and falsifiable. Deduct: similar "beyond the 40" angles will occur to other entrants; novelty survives only if real-data results are surprising and position-aware. |
| Feature & method design | 12/20 | Interpretable, drill/play-identical features; drill-agnostic rep typing; incremental-over-peak-speed framing. Deduct: COD retention recovers its planted trait at only r≈0.45 and speed-regain is weak even on synthetic data; cut detection untested on real drill geometry; no opponent/context features. |
| Evidence on real data | 0/30 | **Largest deduction.** No official data downloaded, schema/file names unverified, no athlete↔player linkage, no outcome variable chosen, no real result of any kind. Synthetic recovery is code validation, worth ~0 as competition evidence. |
| Statistical rigour (design) | 7/10 | Bootstrap CIs, partial correlation, BH-FDR, ablation CV, permutation test, negative control planned. Deduct: no pre-registration of outcome/subgroups yet; ridge-only model; no clustered (team/game) resampling. |
| Writeup & figures | 5/10 | Complete English draft with honest placeholders and AI disclosure; 4 watermarked synthetic figures. Deduct: results section empty by necessity; figures show invented athletes; no real-data story, table, or headline number. |
| Reproducibility & tests | 4/5 | 8/8 unittest pass; one-command pipeline (~15 s); minimal deps; deterministic seeds. Deduct: no CI; loader aliases are guesses until verified. |
| Submission readiness | 0/5 | Not joined, rules not accepted in-browser, deadline/track/paperwork unverified (2027-01-06 23:59 UTC is a working assumption), no Kaggle notebook/writeup created, no GitHub repo yet (main agent). |
| **Total** | **41/100** | |

## Synthetic validation numbers (code check only — never quote as findings)
- n=240 invented players; ablation CV R²: peak-speed-only 0.265 →
  +braking 0.258 → +COD/regain 0.279 → full 0.418; permutation test
  for extra block p≈0.005 (planted signal, so this is expected).
- Latent-trait recovery: peak speed r≈0.85, explosiveness decay
  r≈0.82, braking impulse r≈0.59, COD retention r≈0.45 (weakest link).
- Honest blemish: braking features add ~nothing beyond peak speed in
  the synthetic ablation because planted braking is coupled to
  acceleration capacity — exactly the confound the partial-correlation
  design exists to expose on real data.

## Next steps, in order of score gained per hour
1. **Join + accept rules + download official data** (browser/account
   holder); verify deadline, University Track requirements, file
   names, schema, units, sampling rate, ID linkage. (+readiness,
   unlocks the 30 evidence points)
2. Run loader validation; fix aliases; compute features on real
   drills; sanity-check distributions by position/drill.
3. Pre-commit outcome variable(s) and subgroups *before* association
   hunting; then feature table + ablation + permutation on real data.
4. Fix COD cut-event detection against real drill geometry (biggest
   method weakness); sensitivity to smoothing window.
5. Fill WRITEUP results, replace synthetic figures, independent
   re-score, GitHub public repo, submit well before deadline.
