# Stage: `plot.sh` — Event and Station Plot

## Role

`plot.sh` renders the event and station coordinates from `database.h5` with a
selected plotting backend. The first implementation supports Gnuplot and uses
longitude as X and latitude as Y without map projection.

## Usage

```bash
bash plot.sh --data-dir <dir> --backend gnuplot
```

The default output is `<dir>/figures/event_stations.png`. Use `--output` to
choose another file. The event and station coordinates are extracted by the
data directory's Julia environment when `<dir>/Project.toml` exists.

`scripts/extract_h5.jl` converts selected scalar or one-dimensional HDF5
datasets into tab-separated columns. `scripts/gnuplot/event_stations.gp`
contains only Gnuplot rendering commands.

```bash
julia --project=<dir> scripts/extract_h5.jl \
    <input.h5> <output.dat> <dataset> [<dataset> ...]
```

Scalar columns are broadcast to the longest one-dimensional dataset. Dataset
lengths must otherwise match.

## Waveform comparison

```bash
bash plot_waveforms.sh --data-dir <dir> --backend gnuplot
```

`scripts/extract_waveform_comparison.jl` finds the best trial in the latest
status file (rejecting empty or non-finite aggregate misfits), dynamically
discovers Xcorr `P`/`S` base modules from `/config` (preferring active base
modules present in `status:/misfits` or referenced by active composed modules
before falling back to all configured modules, preferring full-component
modules per phase, and resolving each module's intermediate group via
`/config/<module>/intermediate_key` with legacy fallback
`{operator}{phase}[_{channel}]`), reads only the best-trial row via HDF5
hyperslab slicing, resolves each module's local frequency band index as
`length(band_low) == 1 ? 1 : frequency_index` when reading saved `obs` and
filtering full waveforms, reconstructs synthetic waveforms from the selected
Green's functions and solution moment tensor, and applies each channel's signed
`best_lag` to the full preprocessed waveform before trimming the plotting
window. If one phase is absent, it emits
an empty NaN placeholder panel so the remaining phase still plots cleanly. When
`/config/<module>/filter_order` is absent, it defaults to `4`. Before writing
temporary Gnuplot data, it separately verifies the stored `cc_max` using the
inversion kernel's fixed-window convention (`atol = 1e-4, rtol = 1e-4` to
accommodate both FP64 and FP32 forward precision while still catching 1-sample
shifts).

`plot_waveforms.sh` handles a missing `status/` directory cleanly under
`set -euo pipefail` and validates that at least one station is extracted before
invoking Gnuplot. Both Gnuplot scripts guard degenerate extents/durations.

`scripts/gnuplot/waveform_comparison.gp` renders one physical station per row
and six phase-component columns: P-Z, P-N, P-E, S-Z, S-N, and S-E. Observed
traces are black solid lines and synthetic traces are red solid lines. Axes and
grids are omitted, and P/S panel widths are proportional to their actual time
spans. The default output is
`<dir>/figures/waveform_comparison.png`.

Gnuplot must be installed separately. A headless Linux installation can use
`gnuplot-nox`.
