# Changelog

## 2026-06-05 — v2.3.0 modernization
- Rebuilt onto hpvsim v2.3.0; Tanzania parameters folded into `make_sim` (single-country
  convention).
- Ported data and calibration framework from `hpvsim_1dose`; replaced the dead
  Nov-2023 parameter object.
- Validated the existing calibration under v2.3.0 (baseline ASR ≈ 60.7 vs Globocan 62.5)
  — no recalibration required.
- Added illustrative VIA-vs-HPV screen-&-treat scenarios, smoke + validation tests, CI,
  README, and packaging.
