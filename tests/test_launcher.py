import os
import pytest

from pymv3d import MatViz3DLauncher, GenParams, StressParams


def test_dataset_mode_argv(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    out = str(tmp_path / "dataset.hdf5")
    res = mv.run(
        GenParams(size=40, concentration=2.0, algorithm="Probability Algorithm"),
        StressParams(run=True, solver="fft", mode="dataset", num_rnd_loads=300),
        output=out, stream=False,
    )
    assert res.ok
    argv = " ".join(res.argv)
    for must in ["--size 40", "--concentration 2.0", "--algorithm Probability Algorithm",
                 "--run_stress_calc", "--solver fft", "--stress_mode dataset",
                 "--num_rnd_loads 300", "--output", "--autostart", "--nogui", "--nologo"]:
        assert must in argv, f"missing {must!r}"
    assert os.path.exists(out)


def test_none_fields_are_omitted(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run(GenParams(size=20), output=str(tmp_path / "c.hdf5"), stream=False)
    argv = " ".join(res.argv)
    assert "--points" not in argv          # never set -> omitted
    assert "--concentration" not in argv
    assert "--seed" not in argv
    assert "--periodic" not in argv        # False -> omitted


def test_single_mode_eps_serialization(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run(
        GenParams(size=20),
        StressParams(run=True, mode="single", solver="fft", eps=[1e-3, 0, 0, 0, 0, 0]),
        output=str(tmp_path / "single.hdf5"), stream=False,
    )
    assert "--eps 0.001,0,0,0,0,0" in " ".join(res.argv)


def test_single_mode_rejects_bad_eps():
    with pytest.raises(ValueError):
        StressParams(run=True, mode="single", eps=[1, 2, 3]).to_cli()


@pytest.mark.parametrize("bad", ["wave_spread", "initial_nuclei_count", "hasProbParameters"])
def test_removed_flags_rejected(fake_exe, tmp_path, bad):
    mv = MatViz3DLauncher(fake_exe)
    with pytest.raises(ValueError) as e:
        mv.run_raw({"size": 10, bad: 1}, output=str(tmp_path / "x.hdf5"), stream=False)
    assert bad in str(e.value)


def test_stefan_number_is_accepted(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run(GenParams(size=20, stefan_number=50.0), output=str(tmp_path / "stefan.hdf5"), stream=False)
    assert "--stefan_number 50.0" in " ".join(res.argv)


def test_unknown_flag_rejected(fake_exe):
    mv = MatViz3DLauncher(fake_exe)
    with pytest.raises(ValueError):
        mv.run_raw({"size": 10, "totally_made_up": 1}, stream=False)


def test_texture_argv(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run(GenParams(size=30, texture="rolling", lattice="bcc", scatter=8.0),
                 output=str(tmp_path / "tex.hdf5"), stream=False)
    a = " ".join(res.argv)
    assert "--texture rolling" in a and "--lattice bcc" in a and "--scatter 8.0" in a


def test_voronoi_options_argv(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run(
        GenParams(
            size=30,
            points=50,
            algorithm="Voronoi",
            periodic=True,
            minkowski_p=1.5,
            voronoi_metric_preset="Columnar (Z-axis)",
            voronoi_metric=[1.0, 1.0, 3.0],
            voronoi_mxx=1.0,
            voronoi_myy=1.0,
            voronoi_mzz=3.0,
            material="Cu",
        ),
        output=str(tmp_path / "voronoi.hdf5"),
        stream=False,
    )
    argv = " ".join(res.argv)
    assert "--algorithm Voronoi" in argv
    assert "--periodic" in argv
    assert "--minkowski_p 1.5" in argv
    assert "--voronoi_metric_preset Columnar (Z-axis)" in argv
    assert "--voronoi_metric 1.0,1.0,3.0" in argv
    assert "--voronoi_mzz 3.0" in argv
    assert "--material Cu" in argv


def test_composite_options_argv(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run(
        GenParams(
            size=40,
            algorithm="Composite",
            composite_dim="2d",
            composite_packing="hexagonal",
            fiber_volume_fraction=0.45,
            fibers_per_row=4,
            fiber_aspect_ratio=1.2,
            fiber_angle_scatter=15.0,
            fiber_center_jitter=0.1,
            fiber_allow_overlap=True,
            matrix_material="Epoxy",
            fiber_material="C-fiber",
        ),
        output=str(tmp_path / "composite.hdf5"),
        stream=False,
    )
    argv = " ".join(res.argv)
    assert "--algorithm Composite" in argv
    assert "--composite_dim 2d" in argv
    assert "--composite_packing hexagonal" in argv
    assert "--fiber_volume_fraction 0.45" in argv
    assert "--fibers_per_row 4" in argv
    assert "--fiber_aspect_ratio 1.2" in argv
    assert "--fiber_allow_overlap" in argv
    assert "--matrix_material Epoxy" in argv
    assert "--fiber_material C-fiber" in argv


def test_wave_generation_argv(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run(
        GenParams(
            size=30,
            algorithm="Probability",
            wave_generation=True,
            initial_nuclei=12,
            wave_peak_fraction=0.25,
            wave_end_fraction=0.65,
            wave_coefficient=0.12,
        ),
        output=str(tmp_path / "wave.hdf5"),
        stream=False,
    )
    argv = " ".join(res.argv)
    assert "--wave_generation" in argv
    assert "--initial_nuclei 12" in argv
    assert "--wave_peak_fraction 0.25" in argv
    assert "--wave_end_fraction 0.65" in argv
    assert "--wave_coefficient 0.12" in argv


def test_grain_smooth_argv(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run(GenParams(size=30, algorithm="Probability", grain_smooth=2),
                 output=str(tmp_path / "smooth.hdf5"), stream=False)
    assert "--grain_smooth 2" in " ".join(res.argv)
    assert "--grain_smooth 0" in " ".join(GenParams(size=30, grain_smooth=0).to_cli())
    assert "--grain_smooth" not in GenParams(size=30).to_cli()


def test_get_help_json(fake_exe):
    mv = MatViz3DLauncher(fake_exe)
    schema = mv.get_help_json()
    assert isinstance(schema, dict)
    assert schema.get("application") == "MatViz3D"


def test_fft_solver_options_argv(fake_exe, tmp_path):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run(
        GenParams(size=24, points=100, algorithm="Voronoi", periodic=True, material="Cu"),
        StressParams(run=True, mode="single", eps=[1e-3, 0, 0, 0, 0, 0],
                     fft_scheme="cg", fft_tol=1e-6, fft_max_iter=500,
                     fft_discretization="rotated", fft_void_eta=1e-6,
                     fft_gpu=False, hill_space="full6d", no_fields=True),
        output=str(tmp_path / "fft.hdf5"), stream=False,
    )
    a = " ".join(res.argv)
    for frag in ("--fft_scheme cg", "--fft_tol 1e-06", "--fft_max_iter 500",
                 "--fft_discretization rotated", "--fft_void_eta 1e-06",
                 "--fft_gpu 0", "--hill_space full6d", "--no_fields"):
        assert frag in a, frag


def test_fft_options_omitted_by_default():
    argv = StressParams(run=True, mode="stiffness").to_cli()
    assert not any(t.startswith("--fft_") for t in argv)
    assert "--no_fields" not in argv
    assert StressParams(run=True, mode="stiffness", fft_gpu=True).to_cli()[-2:] == ["--fft_gpu", "1"]


@pytest.mark.parametrize("opts", [
    {"lattice_family": "gyroid_sheet", "cells_per_edge": 2, "relative_density": 0.3,
     "remove_islands": True, "lattice_uniform_wall": True},
    {"neighborhood": "Moore", "thin_layer": True, "layer_direction": "z"},
    {"seed_method": "random", "seed-sigma": 0.3, "material_iso": "2.0,0.38"},
    {"screenshot": "a.png", "dpi": 300, "cell_frame": True, "pdf_vector": True},
    {"form_a": 0.5, "mycelium_mode": "mat", "foam_mode": "walls", "print_min_wall_mm": 0.8},
])
def test_current_cli_options_accepted(fake_exe, opts):
    mv = MatViz3DLauncher(fake_exe)
    res = mv.run_raw({"size": 10, **opts}, stream=False)
    argv = res.argv
    for k, v in opts.items():
        assert f"--{k}" in argv
        if v is True:   # bare flags carry no value
            i = argv.index(f"--{k}")
            assert i + 1 == len(argv) or argv[i + 1].startswith("--")


def test_aspect_sigma_argv():
    cli = GenParams(size=30, algorithm="Probability", aspect_sigma=0.3, aspect_kappa=0.0).to_cli()
    assert cli[cli.index("--aspect_sigma") + 1] == "0.3"
    assert float(cli[cli.index("--aspect_kappa") + 1]) == 0.0
    assert "--aspect_sigma" not in GenParams(size=30).to_cli()
