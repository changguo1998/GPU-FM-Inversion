# AGENTS.md — MT module (`shared/mt/src/MT.jl`)

## Role

SDR (strike/dip/rake) + optional Zhu & Ben-Zion (2013) non-DC (`iso`, `clvd`) → moment tensor conversion in NED coordinate system. Used by `output.jl` for final solution. Separately reimplemented in C++ `forward/src/mt_utils.*` for forward conversion.

Used by: `output.jl`.

## Exports

| Function | Signature | Returns |
|-------------------|--------------------------|--------------------------------------------------------|
| `sdr_to_mt` | `(strike°, dip°, rake°)` or `(strike°, dip°, rake°, iso, clvd)` | `Vector{Float64}[6]`: `[Mxx, Myy, Mzz, Mxy, Mxz, Myz]` |
| `sdr_to_mt_batch` | `(strikes, dips, rakes)` or `(..., isos, clvds)` | `Matrix{Float64}[6 × N]`, each column = one MT |
| `scalar_moment` | `(mt)` | Silver & Jordan (1982) scalar moment `sqrt(sum(M_ij^2)/2)` |
| `moment_to_mw` | `(m0)` | Hanks & Kanamori (1979) Mw from M0 (N·m) |
| `mw_to_moment` | `(mw)` | Inverse Hanks & Kanamori (1979) M0 (N·m) from Mw |
| `normalize_magnitude_method` | `(method)` | Lowercase/validate method in `MAGNITUDE_METHODS` |
| `estimate_magnitude` | `(obs_energy, syn_energy, dot_obs_syn; method, gf_moment)` | NamedTuple `(scalar_moment, magnitude, magnitude_std, n_used, method)` |

`MAGNITUDE_METHODS = ("rms_median", "rms_mean", "lsq_median", "lsq_global")`.
Keep `shared/mt/Project.toml` dependency-free (no `Statistics`).

## Formula

Moment tensor components in NED (North-East-Down) for double-couple source:

```
Mxx = -(sin(2s) sin(d) cos(r) + sin²(s) sin(2d) sin(r))
Myy =  sin(2s) sin(d) cos(r) - cos²(s) sin(2d) sin(r)
Mzz =  sin(2d) sin(r)
Mxy =  cos(2s) sin(d) cos(r) + 0.5 sin(2s) sin(2d) sin(r)
Mxz = -(cos(s) cos(d) cos(r) + sin(s) cos(2d) sin(r))
Myz = -(sin(s) cos(d) cos(r) - cos(s) cos(2d) sin(r))
```

Where: s = strike, d = dip, r = rake (all in radians internally, degrees in API).

Matches legacy `JuliaSourceMechanism.jl` `dc2ts()` implementation.

Non-DC extension (Zhu & Ben-Zion 2013, Frobenius norm `sqrt(2)`):

- `iso` ($\\zeta \\in [-1, 1]$), `clvd` ($\\chi \\in [-0.5, 0.5]$), dimensionless.
- Null axis `b = n × u` in NED; `M_CLVD = (I - 3 b bᵀ) / sqrt(3)`; `M_ISO = sqrt(2/3) I`.
- `M = sqrt(1 - ζ²) * (sqrt(1 - χ²) * M_DC + χ * M_CLVD) + ζ * M_ISO`.
- At `iso = 0, clvd = 0`, returns the exact pure-DC tensor above.

## Coding conventions

- Input angles in degrees; internally converts to radians via `deg2rad`.
- Pure computation — no I/O, no side effects, no HDF5 dependency.
- C++ `sdr_to_mt()` in `forward/src/mt_utils.*` uses identical formulas (radians input — caller converts). Cross-checked by `forward/tests/mt_utils_test.cpp`.
