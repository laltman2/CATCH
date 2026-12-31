# The video analyzer on simulated flows

    python -m CATCH.customization.evaluation.flows benchmarks/flows-3.1.0

`scores.json` has the scores, and `<flow>.csv` the particles that the analyzer
reports, with the true ones.  `docs/evaluation.rst` (Videos) explains them.
The simulation takes about 80 s for a flow, and the analysis about 30 s, on an
Apple M1 Pro; `--videos DIRECTORY` keeps the simulated videos.

`two-pass/` has the same for the `TwoPassFlowAnalyzer` (`--two-pass`), on the
same videos. Its `seconds` are too long, because other programs were running.
Alone, one after the other, one pass and two take 25 and 36 s for `usual`, 31
and 64 s for `fine`, and 29 and 48 s for `crowded`.

Software: CATCH 3.1.0 before its release and pylorenzmie 4.2.0 before its
release, 2026-12-31.
