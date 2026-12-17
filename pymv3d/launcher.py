"""
Thin subprocess wrapper around the MatViz3D command-line interface.

The option registry below is a 1:1 mirror of MatViz3D's `commandline_parser.cpp`
(branch qml-development). Keeping it in one place means:

  * unknown / removed flags are rejected in Python with a clear message,
    instead of the Qt app aborting on `Unknown option` deep inside `QCommandLineParser::process()`;
  * "value" options vs bare boolean flags are handled correctly;
  * syncing with a future C++ change is a single-table edit.

Typical use
-----------
    from pymv3d import MatViz3DLauncher, GenParams, StressParams

    mv = MatViz3DLauncher("/path/to/MatViz3D")

    # 1) generate a microstructure only (Voronoi, periodic, Cu)
    mv.run(GenParams(size=40, points=50, algorithm="Voronoi", periodic=True, material="Cu"),
           output="voronoi.hdf5")

    # 2) generate + full FFT dataset (300 Hill-sampled load cases)
    mv.run(GenParams(size=40, concentration=2.0, algorithm="Probability Algorithm"),
           StressParams(run=True, solver="fft", mode="dataset", num_rnd_loads=300),
           output="dataset.hdf5")

    # 3) effective stiffness only (6 unit-strain solves -> S/C/P/moduli)
    mv.run(GenParams(size=40, concentration=2.0),
           StressParams(run=True, solver="fft", mode="stiffness"),
           output="stiffness.hdf5")
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import dataclass, fields
from typing import Optional, Sequence

log = logging.getLogger("pymv3d")


# ---------------------------------------------------------------------------
#  Option registry — mirror of commandline_parser.cpp::setupParser
# ---------------------------------------------------------------------------
# name -> takes a value?  (False => bare boolean flag)
# This is the *only* place that has to change when the C++ CLI changes.
_VALUE_OPTIONS = {
    # config & execution
    "config", "seed", "np", "output", "csv", "select",
    # cube geometry & nucleation
    "size", "points", "concentration",
    "seed-method", "seed_method", "seed-sigma", "seed_sigma",
    # algorithm
    "algorithm",
    "neighborhood", "polycrystall_neighborhood",      # Polycrystall CA stencil
    "layer-direction", "layer_direction",
    # voronoi tessellation & riemannian metric
    "minkowski_p", "voronoi_metric_preset", "voronoi_metric",
    "voronoi_mxx", "voronoi_myy", "voronoi_mzz",
    "voronoi_mxy", "voronoi_myz", "voronoi_mxz",
    # composite (fiber-reinforced RVE)
    "composite_dim", "composite_packing", "fiber_volume_fraction", "fibers_per_row",
    "fiber_aspect_ratio", "fiber_angle_scatter", "fiber_center_jitter",
    "matrix_material", "fiber_material",
    # probability cellular automaton
    "prob_preset", "prob_matrix_mode",
    "halfaxis_a", "halfaxis_b", "halfaxis_c",
    "orientation_angle_a", "orientation_angle_b", "orientation_angle_c",
    "ellipse_order", "stefan_number",
    "initial_nuclei", "wave_peak_fraction", "wave_end_fraction", "wave_coefficient",
    "grain_smooth",                                    # cleanup after growth, Polycrystall too
    "aspect_sigma", "aspect_kappa",                    # Probability: half-axis b of each grain
    # lattice: family, density, imperfections
    "lattice_family", "cells_per_edge", "relative_density",
    "lattice_grading", "lattice_jitter", "lattice_smooth",
    "lattice_union", "lattice_subtract", "lattice_subtract_size",
    "lattice_metric_y", "lattice_metric_z", "lattice_cell_mm",
    "spinodoid_theta_x", "spinodoid_theta_y", "spinodoid_theta_z",
    "fourier_terms", "fourier_kmin", "fourier_kmax", "fourier_decay",
    "fourier_file", "fourier_symmetry", "noise_smooth", "plate_hole",
    "honeycomb_angle", "honeycomb_rib", "honeycomb_custom",
    "assembly_struts", "assembly_plates", "assembly_shells", "assembly_holes",
    "assembly_spread", "assembly_file",
    "foam_mode", "foam_frame", "foam_bubbles", "foam_file",
    "mycelium_mode", "mycelium_length", "mycelium_spores", "mycelium_unit",
    "mycelium_angle", "mycelium_wiggle", "mycelium_fuse", "mycelium_taper",
    "mycelium_binding", "mycelium_align", "mycelium_anchors", "mycelium_poor",
    "mycelium_file",
    "form_a", "form_b", "form_c",
    # printability thresholds
    "print_min_wall_mm", "print_max_overhang_deg", "print_max_thin_fraction",
    "print_max_island_vox", "print_max_components", "print_max_unsupported_fraction",
    "print_min_directions",
    # material & crystallographic texture
    "material", "material_iso", "material_ti", "texture", "lattice", "scatter",
    # stress analysis
    "solver", "stress_mode", "eps", "num_rnd_loads", "working_directory",
    "hill_space", "local_criterion", "yield_stress", "yield_percentile",
    "fft_scheme", "fft_tol", "fft_max_iter", "fft_discretization", "fft_void_eta",
    "fft_gpu",                                         # 1 | 0, takes a value
    # headless screenshot
    "screenshot", "dpi", "background", "width_cm", "view_size", "outlines",
    # GUI entry points
    "browse", "neural",
}

_FLAG_OPTIONS = {
    "autostart", "nogui", "nologo", "no-logo", "animate",
    "periodic", "fiber_allow_overlap", "wave_generation",
    "run_stress_calc", "help-json", "json-help",
    "lattice_uniform_wall", "remove_islands", "require_printable",
    "no_fields", "cell_frame", "pdf_vector", "neural_compare",
    "thin-layer", "thin_layer",                        # Polycrystall: seeds on one plane
}

_KNOWN_OPTIONS = _VALUE_OPTIONS | _FLAG_OPTIONS

# Flags the *old* launcher used that no longer exist in the parser.
# Passing them would make the Qt app abort; we catch them early and explain.
_REMOVED_OPTIONS = {
    "wave_spread": "removed from the CLI",
    "initial_nuclei_count": "removed from the CLI; use --initial_nuclei instead",
    "hasProbParameters": "auto-derived now: it is set true automatically when any "
                         "halfaxis_* / orientation_angle_* option is given",
}


@dataclass
class GenParams:
    """Microstructure-generation options. Unset (None) fields and False boolean flags
    are omitted from the command line, so MatViz3D falls back to its own defaults."""
    size: int
    points: Optional[int] = None            # mutually exclusive with concentration
    concentration: Optional[float] = None   # % of cube volume; wins over points
    algorithm: Optional[str] = "Probability Algorithm"
    seed: Optional[int] = None              # omit -> MatViz3D seeds from time()
    np: Optional[int] = None                # threads; omit -> physical core count
    periodic: bool = False                  # wrap grains/fibers across cell faces
    animate: bool = False                   # step iteration by iteration
    material: Optional[str] = None          # database material (e.g. Cu, Fe, Al, W)

    # Voronoi tessellation & Riemannian metric
    minkowski_p: Optional[float] = None     # Lp metric exponent (default: 2.0)
    voronoi_metric_preset: Optional[str] = None  # e.g. "Sphere (Circle)", "Columnar (Z-axis)", etc.
    voronoi_metric: Optional[str | Sequence[float]] = None  # "mxx,myy,mzz[,mxy,myz,mxz]"
    voronoi_mxx: Optional[float] = None
    voronoi_myy: Optional[float] = None
    voronoi_mzz: Optional[float] = None
    voronoi_mxy: Optional[float] = None
    voronoi_myz: Optional[float] = None
    voronoi_mxz: Optional[float] = None

    # Composite (fiber-reinforced RVE)
    composite_dim: Optional[str] = None     # 1d | 2d | 3d
    composite_packing: Optional[str] = None # square | hexagonal
    fiber_volume_fraction: Optional[float] = None # target Vf in (0, 1)
    fibers_per_row: Optional[int] = None
    fiber_aspect_ratio: Optional[float] = None
    fiber_angle_scatter: Optional[float] = None
    fiber_center_jitter: Optional[float] = None
    fiber_allow_overlap: bool = False
    matrix_material: Optional[str] = None   # matrix constituent from DB (e.g. Epoxy)
    fiber_material: Optional[str] = None    # fiber constituent from DB (e.g. C-fiber)

    # Probability cellular automaton
    prob_preset: Optional[str] = None       # shape preset
    prob_matrix_mode: Optional[str] = None  # volume | surface
    halfaxis_a: Optional[float] = None
    halfaxis_b: Optional[float] = None
    halfaxis_c: Optional[float] = None
    orientation_angle_a: Optional[float] = None
    orientation_angle_b: Optional[float] = None
    orientation_angle_c: Optional[float] = None
    ellipse_order: Optional[float] = None
    stefan_number: Optional[float] = None
    wave_generation: bool = False
    initial_nuclei: Optional[int] = None
    wave_peak_fraction: Optional[float] = None
    wave_end_fraction: Optional[float] = None
    wave_coefficient: Optional[float] = None

    # Cleanup after growth (Probability, Polycrystall): majority passes 0..10, then only the
    # largest part of every grain. Needs a MatViz3D build that has --grain_smooth.
    grain_smooth: Optional[int] = None

    # Probability: a half-axis b of its own for every grain, b_g = b * exp(aspect_sigma * z_g), z_g ~ N(0, 1)
    # per grain id (0..1.5, 0 = one kernel); aspect_kappa couples volume and elongation (0..4, default 1.5:
    # volume about independent of b_g for b/a 1.3..2; 0: elongated grains grow smaller). Needs a MatViz3D
    # build that has --aspect_sigma; HDF5 geometry/grain_aspect holds b_g/a per id.
    aspect_sigma: Optional[float] = None
    aspect_kappa: Optional[float] = None

    # Crystallographic texture preset (fills Parameters::textureComponents)
    texture: Optional[str] = None    # random|extrusion|rolling|recrystallization|shear|scattered_cube
    lattice: Optional[str] = None    # fcc|bcc (needs texture)
    scatter: Optional[float] = None  # degrees (needs texture)

    def to_cli(self) -> list[str]:
        args: list[str] = []
        for f in fields(self):
            v = getattr(self, f.name)
            if v is None:
                continue
            if f.name in _FLAG_OPTIONS:
                if v:
                    args.append(f"--{f.name}")
            else:
                if isinstance(v, (list, tuple)):
                    args += [f"--{f.name}", ",".join(str(x) for x in v)]
                else:
                    args += [f"--{f.name}", str(v)]
        return args


@dataclass
class StressParams:
    """Stress / homogenization options."""
    run: bool = False                       # -> --run_stress_calc
    solver: str = "fft"                     # ansys|fft
    mode: str = "dataset"                   # single|dataset|stiffness
    eps: Optional[Sequence[float]] = None   # 6 comps for mode="single": exx,eyy,ezz,exy,eyz,exz
    num_rnd_loads: Optional[int] = None
    working_directory: Optional[str] = None
    # FFT solver controls (None -> MatViz3D defaults)
    fft_scheme: Optional[str] = None           # auto | basic | cg
    fft_tol: Optional[float] = None            # convergence tolerance
    fft_max_iter: Optional[int] = None         # CPU iteration cap
    fft_discretization: Optional[str] = None   # auto | continuous | rotated
    fft_void_eta: Optional[float] = None       # void stiffness / solid C11
    fft_gpu: Optional[bool] = None             # True -> "1", False -> "0" (CPU)
    hill_space: Optional[str] = None           # auto | deviatoric5d | full6d
    no_fields: bool = False                    # skip per-voxel fields in HDF5

    def to_cli(self) -> list[str]:
        if not self.run:
            return []
        args = ["--run_stress_calc", "--solver", self.solver, "--stress_mode", self.mode]
        if self.mode == "single":
            if self.eps is None or len(self.eps) != 6:
                raise ValueError("stress_mode='single' requires eps with exactly 6 components")
            args += ["--eps", ",".join(str(x) for x in self.eps)]
        if self.num_rnd_loads is not None:
            args += ["--num_rnd_loads", str(self.num_rnd_loads)]
        if self.working_directory is not None:
            args += ["--working_directory", self.working_directory]
        for name in ("fft_scheme", "fft_tol", "fft_max_iter", "fft_discretization",
                     "fft_void_eta", "hill_space"):
            v = getattr(self, name)
            if v is not None:
                args += [f"--{name}", str(v)]
        if self.fft_gpu is not None:
            args += ["--fft_gpu", "1" if self.fft_gpu else "0"]
        if self.no_fields:
            args.append("--no_fields")
        return args


@dataclass
class RunResult:
    returncode: int
    output_file: Optional[str]
    argv: list[str]
    stdout: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and (
            self.output_file is None or os.path.exists(self.output_file)
        )


class MatViz3DLauncher:
    def __init__(self, exe_path: str):
        if not os.path.exists(exe_path):
            log.warning("Executable path does not exist yet: %s", exe_path)
        self.exe_path = exe_path

    # -- high-level -----------------------------------------------------------
    def run(
        self,
        gen: GenParams,
        stress: Optional[StressParams] = None,
        *,
        output: Optional[str] = None,
        nogui: bool = True,
        autostart: bool = True,
        nologo: bool = True,
        extra: Optional[dict] = None,
        timeout: Optional[float] = None,
        stream: bool = True,
        check: bool = False,
    ) -> RunResult:
        """Build the command line from dataclasses and run MatViz3D once.

        `extra` lets you pass options not yet modelled here (validated against
        the registry). `check=True` raises on a non-zero exit or missing output.
        """
        argv = [self.exe_path] + gen.to_cli()
        if stress is not None:
            argv += stress.to_cli()
        if output is not None:
            argv += ["--output", output]
        if autostart:
            argv += ["--autostart"]
        if nogui:
            argv += ["--nogui"]
        if nologo:
            argv += ["--nologo"]
        if extra:
            argv += self._extra_to_cli(extra)

        self._validate(argv)
        return self._exec(argv, output, timeout=timeout, stream=stream, check=check)

    # -- low-level (dict passthrough, still validated) ------------------------
    def run_raw(self, options: dict, *, output: Optional[str] = None,
                timeout: Optional[float] = None, stream: bool = True,
                check: bool = False) -> RunResult:
        argv = [self.exe_path] + self._extra_to_cli(options)
        if output is not None and "output" not in options:
            argv += ["--output", output]
        self._validate(argv)
        out = output or options.get("output")
        return self._exec(argv, out, timeout=timeout, stream=stream, check=check)

    # -- schema / agent introspection ----------------------------------------
    def get_help_json(self, *, timeout: Optional[float] = 10.0) -> dict:
        """Run MatViz3D with --help-json and return the parsed JSON schema dict."""
        argv = [self.exe_path, "--help-json"]
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to get help-json (exit {proc.returncode}): {proc.stderr}")
        stdout = proc.stdout.strip()
        idx = stdout.find("{")
        if idx != -1:
            stdout = stdout[idx:]
        return json.loads(stdout)

    # -- helpers --------------------------------------------------------------
    @staticmethod
    def _extra_to_cli(options: dict) -> list[str]:
        args: list[str] = []
        for key, val in options.items():
            if key in _FLAG_OPTIONS:
                if val:
                    args.append(f"--{key}")
            else:
                if isinstance(val, (list, tuple)):
                    args += [f"--{key}", ",".join(str(x) for x in val)]
                else:
                    args += [f"--{key}", str(val)]
        return args

    @staticmethod
    def _validate(argv: Sequence[str]) -> None:
        for tok in argv:
            if not tok.startswith("--"):
                continue
            name = tok[2:]
            if name in _REMOVED_OPTIONS:
                raise ValueError(
                    f"--{name} is not accepted by the current MatViz3D CLI "
                    f"({_REMOVED_OPTIONS[name]}). Remove it from your call."
                )
            if name not in _KNOWN_OPTIONS:
                raise ValueError(
                    f"--{name} is not a known MatViz3D option. Known value options: "
                    f"{sorted(_VALUE_OPTIONS)}; flags: {sorted(_FLAG_OPTIONS)}."
                )

    def _exec(self, argv, output_file, *, timeout, stream, check) -> RunResult:
        log.info("Running: %s", " ".join(argv))
        captured: list[str] = []
        try:
            proc = subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            for line in proc.stdout:            # live streaming, like the original
                captured.append(line)
                if stream:
                    print(line, end="", flush=True)
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            log.error("MatViz3D timed out after %ss", timeout)
            return RunResult(-1, None, list(argv), "".join(captured))
        except Exception as e:  # noqa: BLE001  (surface any launch failure)
            log.error("Failed to launch MatViz3D: %s", e)
            return RunResult(-1, None, list(argv), "".join(captured))

        res = RunResult(proc.returncode, output_file, list(argv), "".join(captured))
        if check and not res.ok:
            raise RuntimeError(
                f"MatViz3D failed with code {res.returncode}; output: {res.output_file}\n"
                f"{res.stdout}"
            )
        return res
