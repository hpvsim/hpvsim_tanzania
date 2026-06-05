# Project Engineering Score

- **Project**: `/Users/robynstuart/gf/hpvsim_tanzania`
- **Tier**: 2 (Small-scale project used by multiple people or projects)
- **Overall Score**: 75/100
- **Status**: PASS
- **Date**: 2026-06-05
- **Version**: idm-eng-plugin:eng-quality-checker v1.3_2026.04.13
- **Time spent**: 121s

## Summary

| Category | Score | Weight |
| -- | -- | -- |
| Quality | 74/100 | 40% |
| Usability | 76/100 | 40% |
| Safety | 74/100 | 20% |
| **Total** | **75/100** | 100% |

| Metric | Score | Notes |
| -- | -- | -- |
| correct | 7/10 | 4 tests (pars load, debug smoke, ASR validation vs Globocan 62.5, scenario build/run); no serious bugs. Full ASR test excluded from CI filter; few edge-case tests. |
| clear | 8/10 | Clean 5-file modular structure, docstrings throughout, README file-purpose table. Minor: magic-number constants lack inline citations. |
| concise | 9/10 | No duplication; libraries used appropriately; no dead code. |
| simple | 8/10 | Three clearly named entry points with sensible defaults; `to_run` comment/uncomment pattern is a minor sharp edge; relative data paths assume CWD. |
| powerful | 7/10 | Good kwargs on `make_sim`/`make_st`; mixing/layer_probs/init dist inlined with no override pass-through. |
| performant | 7/10 | Thread caps set, debug mode for fast iteration, no obvious inefficiencies; no benchmarks. |
| documented | 8/10 | Thorough README + docstrings; no tutorial/notebook. |
| accessible | 8/10 | MIT license, CHANGELOG, CI, 1-command install; no CONTRIBUTING or packaging metadata. |
| compliant | 9/10 | MIT license, no secrets, all deps permissive, public data. Minor: provenance only in README. |
| reproducible | 5/10 | Git + `rand_seed` determinism; only `hpvsim` pinned, no version tags or lock file. |

The repo is in good shape for a Tier 2 handover: modular, documented, MIT-licensed, tested, and CI-wired, with the calibration validated under v2.3.0 (ASR 60.7 vs 62.5). The biggest gaps are reproducibility (unpinned secondary dependencies, no version tag) and the absence of a tutorial. No correctness or compliance failures.

## Recommendations

1. **[reproducible] — Pin secondary dependencies** *(quick; automated: yes)*
   Pin `sciris`, `numpy`, `pandas`, `matplotlib` to `>=` floors in `requirements.txt` (not just `hpvsim==2.3.0`), so a fresh install is reproducible.
2. **[reproducible] — Tag a release** *(quick; automated: yes)*
   Add a semantic-version git tag (e.g. `v1.0.0`) once merged, marking the v2.3.0 baseline.
3. **[correct] — Run the full validation in CI** *(quick; automated: yes)*
   The `~8s` full-resolution `test_baseline_asr_in_range` is excluded by the CI `-k "debug or load or scenarios"` filter. Either include it (it's fast enough) or add a dedicated CI step so the ASR target is guarded on every push.
4. **[correct] — Add edge-case tests** *(medium; automated: yes)*
   Add tests for e.g. an intervention with zero coverage (no effect), and that `debut_bias` shifts debut — raising coverage beyond the main workflow.
5. **[clear / correct] — Cite magic-number constants inline** *(quick; automated: yes)*
   Add short source comments to `_INIT_GENOTYPE_DIST`, `_DEFAULT_MIXING`, and `init_hpv_prev` in `run_sim.py` (provenance currently only in the README).
6. **[documented / simple] — Add a short tutorial** *(medium; automated: no)*
   A `tutorial.ipynb` or `tutorial.md` walking through run → scenarios → plot would lift `documented` and `simple`, and aid the handover to Vian.
7. **[simple] — CLI flags for calibration modes** *(medium; automated: yes)*
   Replace the `to_run` comment/uncomment pattern in `run_calibration.py` with `argparse` flags (`--run` / `--plot`).

## Full Results

```yaml
project: /Users/robynstuart/gf/hpvsim_tanzania
tier: 2
overall_score: 75
failed: false
quality:
  correct:    {score: 7, weight: 7, reason: "4 tests covering main workflows incl. ASR validation; no serious bugs; full ASR test excluded from CI filter; few edge-case tests."}
  clear:      {score: 8, weight: 2, reason: "Clean modular 5-file structure, docstrings throughout, README file table; magic-number constants lack inline citations."}
  concise:    {score: 9, weight: 1, reason: "No duplication; libraries used appropriately; no dead code."}
usability:
  simple:     {score: 8, weight: 3, reason: "Three clear entry points with defaults; to_run comment pattern and relative data paths are minor sharp edges."}
  powerful:   {score: 7, weight: 2, reason: "Good kwargs; mixing/layer_probs/init dist inlined without override pass-through."}
  performant: {score: 7, weight: 2, reason: "Thread caps + debug mode; no obvious inefficiencies; no benchmarks."}
  documented: {score: 8, weight: 2, reason: "Thorough README + docstrings; no tutorial."}
  accessible: {score: 8, weight: 1, reason: "MIT license, CHANGELOG, CI, 1-command install; no CONTRIBUTING/packaging metadata."}
safety:
  compliant:    {score: 9, weight: 6, reason: "MIT, no secrets, permissive deps, public data; provenance only in README."}
  reproducible: {score: 5, weight: 4, reason: "Git + rand_seed determinism; only hpvsim pinned; no version tags/lock file."}
```
