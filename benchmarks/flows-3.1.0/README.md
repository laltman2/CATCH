# The video analyzer on simulated flows

    python -m CATCH.customization.evaluation.flows benchmarks/flows-3.1.0

`scores.json` has the scores, and `<flow>.csv` the particles that the analyzer
reports, with the true ones.  `docs/evaluation.rst` (Videos) explains them.
The simulation takes about 80 s for a flow, and the analysis about 30 s, on an
Apple M1 Pro; `--videos DIRECTORY` keeps the simulated videos.

Software: CATCH 3.1.0 before its release and pylorenzmie 4.2.0 before its
release, 2026-12-31.
