# CLAUDE.md

Guidance for AI coding sessions in this repository. Read this before changing code.

## What this is

Repository `matviz3d-py`; import package and PyPI distribution `pymv3d`.

`pymv3d` is a thin Python bridge to **MatViz3D** (C++/Qt6 polycrystalline
microstructure generator + FFT/ANSYS homogenizer, repo `MME-NTU-KhPI/MatViz3D`,
branch `qml-development`). It does two things and nothing else:

1. **`launcher.py`** — build a MatViz3D command line and run the binary headless
   (`subprocess`), for microstructure generation and stress/homogenization.
2. **`reader.py`** — load MatViz3D's HDF5 output into NumPy: voxel grids,
   per-grain orientations, effective S/C/P tensors, per-voxel stress/strain
   fields, and macro (applied-strain → avg-stress) response, plus geometry/run metadata.

It is the CLI-wrapper half of the project's PIML data pipeline. It does **not**
bind any C++ (no pybind11); the interchange format is HDF5 on disk. If in-loop,
zero-copy access is ever needed, that is a separate future effort binding the
header-only FFT core — do not fold it into this package.

## Layout

```
pymv3d/
  launcher.py   MatViz3DLauncher, GenParams, StressParams, RunResult
  reader.py     MatViz3DResult, Col (IntEnum for the 22-col results table)
  __init__.py   public API
tests/
  conftest.py   synthetic HDF5 fixture + fake-exe fixture
  test_reader.py, test_launcher.py
examples/
```

## The one rule that matters: mirror the C++ contract

Two pieces of this package are hand-mirrors of MatViz3D source. When the C++
changes, these must be updated in lockstep — there is no automatic sync.

1. **CLI option registry** in `launcher.py` (`_VALUE_OPTIONS`, `_FLAG_OPTIONS`,
   `_REMOVED_OPTIONS`) mirrors
   [`commandline_parser.cpp::setupParser`](https://github.com/MME-NTU-KhPI/MatViz3D/blob/qml-development/commandline_parser.cpp).
   If you add/rename/remove a `parser.addOption(...)` there, update the registry
   here. Removed flags should be moved into `_REMOVED_OPTIONS` with a reason, not
   silently deleted, so old scripts get a clear error.

2. **HDF5 schema + column layout** in `reader.py` mirrors the writers in
   `stressanalysis_fft.cpp`, `stressanalysis.cpp`, `stressanalysiscontroller.cpp`
   (all via `hdf5wrapper.cpp`), and the `ResCol` enum in `fft_solver_session.hpp`.
   If a dataset name or a results column changes there, update `Col` and the
   accessor here.

Synced against upstream commit `5634b75` (`qml-development`, 2026-12-13): the registry
holds every `parser.addOption(...)` of `setupParser` (138 value options, 20 bare flags,
aliases included). `--help-json` of the binary lists the primary names only and marks
`fft_gpu` / `honeycomb_custom` as `bool`, but both take a value (`1|0`, `true|false`).

## MatViz3D CLI (current, qml-development)

- **Execution / Control**: `--nogui`, `--autostart`, `--nologo` (`--no-logo`), `--animate`, `--np <threads>`, `--seed <uint>`, `--output <file>`, `--help-json`.
- **Grid Geometry & Nucleation**: `--size <n>`, `--points <n>` **or** `--concentration <pct>`, `--algorithm Voronoi|Composite|Probability|Moore|Neumann|Radial|DLCA`, `--periodic`, `--material <name>`.
- **Voronoi & Riemannian Metric**: `--minkowski_p <p>`, `--voronoi_metric_preset <preset>`, `--voronoi_metric <mxx,myy,mzz[,mxy,myz,mxz]>`, `--voronoi_mxx|myy|mzz|mxy|myz|mxz <val>`.
- **Composite (Fiber RVE)**: `--composite_dim 1d|2d|3d`, `--composite_packing square|hexagonal`, `--fiber_volume_fraction <frac>`, `--fibers_per_row <n>`, `--fiber_aspect_ratio <ratio>`, `--fiber_angle_scatter <deg>`, `--fiber_center_jitter <val>`, `--fiber_allow_overlap`, `--matrix_material <name>`, `--fiber_material <name>`.
- **Probability CA**: `--prob_preset <preset>`, `--prob_matrix_mode volume|surface`, `--halfaxis_a|b|c <val>`, `--orientation_angle_a|b|c <deg>`, `--ellipse_order <p>`, `--stefan_number <val>`, `--wave_generation`, `--initial_nuclei <count>`, `--wave_peak_fraction <frac>`, `--wave_end_fraction <frac>`, `--wave_coefficient <val>`, `--grain_smooth <0..10>` (cleanup after growth, Polycrystall too; needs a MatViz3D build that has it), `--aspect_sigma <0..1.5>` / `--aspect_kappa <0..4>` (a half-axis b per grain and its volume coupling; MatViz3D branch feature/grain-aspect-scatter and later).
- **Texture**: `--texture random|extrusion|rolling|recrystallization|shear|scattered_cube`, `--lattice fcc|bcc`, `--scatter <deg>`.
- **Stress**: `--run_stress_calc`, `--solver ansys|fft`, `--stress_mode single|dataset|stiffness`, `--eps exx,eyy,ezz,exy,eyz,exz` (tensor shear), `--num_rnd_loads <count>`, `--working_directory <dir>`, `--hill_space`, `--local_criterion`, `--yield_stress`, `--yield_percentile`, `--no_fields`.
- **FFT solver** (fields of `StressParams`): `--fft_scheme auto|basic|cg`, `--fft_tol <tol>`, `--fft_max_iter <n>`, `--fft_discretization auto|continuous|rotated`, `--fft_void_eta <eta>`, `--fft_gpu 1|0`.
- **Lattice, printability, screenshot, GUI entry points**: in the registry, passed through `extra=` / `run_raw` (no dataclass fields).

Gotchas baked into the wrapper:
- `--hasProbParameters` is auto-derived when any `halfaxis_*` or `orientation_angle_*` is set. Do not pass it.
- `--wave_spread` was removed from the CLI.
- `--initial_nuclei_count` was renamed to `--initial_nuclei`.
- `--stefan_number` has been re-introduced and is accepted.
- `stiffness` mode writes tensors, solver metadata, and voxels/geometry when available.

## HDF5 schema (as written by the C++)

```
/last_set                       int    run counter — NOT data, reader ignores it
/{n}/                           group  one run, n = 1,2,3,... (1-based)
    voxels            int32 [S,S,S]     grain id per voxel
    cubeSize          int   scalar      S
    numPoints         int   scalar      seed points (grains can be fewer, see geometry/numGrains)
    local_cs          float [G,k]       per-grain orientation rows
    algorithm         string scalar     e.g. Voronoi, Composite, Probability
    solver            string scalar     fft | ansys
    seed              int   scalar      RNG seed
    iterations_total  int   scalar      total FFT iterations (stiffness mode)
    geometry/                   group   geometry configuration & parameters
        algorithm, seed, cubeSize, numPoints, points_mode, is_periodic, minkowski_p, ...
        numGrains       int             grain ids present in voxels; files of older builds lack it:
                                        count np.unique(voxels) > 0
        parameters_json string          full parameters as serialized JSON
        parameters_summary string       human-readable summary string
    S_matrix|C_matrix|P_matrix  float [6,6]  effective compliance/stiffness/nu
    Effective_Moduli  float [6]         1/S_ii
    ls_{k}/                     group    load step k = 1..num_loads
        results        float [nvox,22]  per-voxel table (see below)
        results_avg|max|min  float [22] column-wise reductions
        eps_as_loading float [6]         applied macro strain
```

`results` 22 columns — `enum ResCol` in `fft_solver_session.hpp`:

```
0 ID | 1..3 X,Y,Z (0-based voxel coords) | 4..6 UX,UY,UZ (0 for FFT)
7..12  SX,SY,SZ,SXY,SYZ,SXZ              Cauchy stress [Pa]
13..18 EpsX,EpsY,EpsZ,EpsXY,EpsYZ,EpsXZ  ENGINEERING strain (shear = 2·eps_tensor)
19 USUM | 20 SEQV (von Mises) | 21 EpsEQV
```

Row index for a voxel is `idx = iz*S*S + iy*S + ix`; `ID = idx+1`. The reader
never relies on row order — it scatters by the X,Y,Z columns.

Interpretation notes for downstream work:
- `local_cs` rows are Bunge ZXZ Euler angles in MatViz3D's own convention. The
  ANSYS path uses ZXY Tait-Bryan; do not assume the two are interchangeable
  without the rotation-matrix intermediary. (This package just returns the raw
  array; conversion is the caller's responsibility.)
- Strain columns are engineering shear, whereas `eps_as_loading` is the applied
  macro strain tensor. Keep the factor-of-2 in mind when relating them.

## Conventions

- Sets addressed by 0-based position `g` (g=0 → HDF5 group `"1"`).
  `MatViz3DResult.set_ids` exposes the 1-based names.
- Dataclass fields left `None` or boolean flags left `False` are omitted from the command line (→ C++ default).
  Preserve this; do not emit `--opt None` or `--periodic False`.
- Prose/code comments in English; the wider MatViz3D project mixes English and
  Ukrainian, code comments are English.
- Reader opens the file per call (context-managed) and caches only small scalar
  metadata. Keep large arrays out of the cache.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

`tests/conftest.py` fabricates a schema-accurate HDF5 (a `dataset`-mode set with
`ls_` groups + tensors + geometry subgroup, and a `stiffness`-mode set with only tensors)
plus a cross-platform fake executable that echoes argv and simulates `--help-json`.
No real MatViz3D binary is required. Any schema or CLI change should come with a
matching test update.

## Non-goals

- No C++ bindings, no Qt in the import path, no OpenGL.
- No plotting/analysis beyond returning clean NumPy — keep those in notebooks or
  the ML repo that consumes this.
