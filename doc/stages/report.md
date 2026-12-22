# Stage: `scripts/report.jl` — Markdown Report

## Role

`report.jl` is an optional presentation stage after `output.jl`. It reads the
compact `result.toml` result and writes a human-readable `report.md`. It does
not read waveforms or Green's functions and does not recompute any misfit.

## Usage

```bash
DATA_DIR=<dir> julia scripts/report.jl
# or
julia scripts/report.jl <dir>
```

The input is `<dir>/result.toml`; the output is `<dir>/report.md`. When both a
positional `<dir>` argument and `DATA_DIR` are provided, the positional
argument takes precedence; blank `DATA_DIR` values are rejected. `report.jl`
uses only Julia standard libraries (`Printf`, `TOML`) so it can run standalone
without `--project`. The normal `driver.sh` workflow runs this stage
automatically after `output.jl`.

## Report sections

- Summary: iteration/trial counts and convergence reason.
- Best-fit solution: SDR, ISO/CLVD, latitude/longitude/depth/location_idx,
  derived magnitude (Mw), scalar moment M0 (N·m), magnitude method, origin time
  and shift, duration, frequency/duration indices, and moment tensor in NED
  order (`[Mxx, Myy, Mzz, Mxy, Mxz, Myz]`).
- Uncertainty: available SDR/ISO/CLVD/location/magnitude/origin-time statistics
  and frequency test curve.
- Phase quality: cross-correlation, signed time shift (s), and per-module misfit
  by phase.
- Station summary: phase count, mean cross-correlation, raw per-module misfit,
  and total misfit.

Missing, blank strings, NaN, all-non-finite/empty arrays (such as `[[NaN]]`),
or not-yet-implemented values are shown as `N/A`. Misfit columns use the
module names and order recorded in `result.toml`, with table headers escaped
for Markdown. Unexpected `format_version` values emit a warning to stderr.
