"""Path ZPE, fixed-dihedral projection, input verification and rediagonalization."""

from types import SimpleNamespace

import numpy as np
import pytest

from UMRR.config import InitialConditionConfig
from UMRR.constants import ANGSTROM_TO_BOHR, ELECTRON_MASS_TO_AMU
from UMRR.direct_internal import DirectDihedral
from UMRR.qchem_runner import NORMAL_TERMINATION_TEXT, write_qchem_provenance
from UMRR.vibrations import RotorGrid, solve_weighted_rotor
from UMRR.zpe import ZPEProfile, qchem_profile, transverse_frequencies


def test_constraint_curvature_and_projection_remove_only_the_torsion():
    # Hessian of a quadratic in Cartesian coordinates plus lambda*phi.
    # At fixed phi the linear-in-phi term must leave all frequencies unchanged.
    xyz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [-1.0, -0.8, 2.0]])
    rotor = DirectDihedral(0, 1, 2, 3)
    masses = np.array([2000.0, 30000.0, 30000.0, 2000.0])
    root = np.repeat(np.sqrt(masses), 3)
    step = 0.0003
    eye = np.eye(xyz.size).reshape(-1, 4, 3)

    def angle(x):
        return rotor.value(x)

    curvature = np.array(
        [
            [
                (
                    angle(xyz + step * (i + j))
                    - angle(xyz + step * (i - j))
                    - angle(xyz + step * (j - i))
                    + angle(xyz - step * (i + j))
                )
                / (4 * step**2)
                for i in eye
            ]
            for j in eye
        ]
    )
    grad = rotor.derivative(xyz).ravel() / root
    omega = 0.003
    slope = 0.007
    h = omega**2 * np.eye(12) - np.outer(grad, grad) + slope * curvature / np.outer(root, root)
    w = transverse_frequencies(xyz, masses, rotor, h, slope)
    assert len(w) == 5
    np.testing.assert_allclose(w, omega, rtol=5e-7)
    assert np.max(abs(transverse_frequencies(xyz, masses, rotor, h, 0) - omega)) > 1e-5
    with pytest.raises(ValueError, match="Unstable"):
        transverse_frequencies(xyz, masses, rotor, -np.eye(12), 0)


def _potential():
    angles = np.arange(8) * np.pi / 4

    def at(phi):
        return np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [np.cos(phi), np.sin(phi), 2.0]]
        ), None

    return SimpleNamespace(
        coordinates=SimpleNamespace(
            has_rotor=True,
            symbols=["H", "O", "O", "H"],
            masses=np.array([1837.0, 29157.0, 29157.0, 1837.0]),
            rotor=DirectDihedral(0, 1, 2, 3),
            mass_metric=lambda x: np.diag([5000.0]),
        ),
        path_angles=angles,
        shared_path=SimpleNamespace(at=at),
        path_potential=lambda phi, nu: 0.0,
        reference_path_energy=lambda phi: 0.0,
        basins=[dict(minimum_angle=0.0), dict(minimum_angle=np.pi)],
        boundaries=np.array([np.pi / 2, 3 * np.pi / 2]),
    )


def test_constant_shift_cancels_and_nonconstant_profile_changes_eigenfunctions():
    p = _potential()
    z = np.full(8, 0.02)
    knots = p.path_angles
    bare = RotorGrid(p, 100)
    flat = RotorGrid(p, 100, ZPEProfile(knots, z))
    np.testing.assert_array_equal(bare.effective, flat.effective)
    np.testing.assert_array_equal(flat.offsets, [0.0, 0.0])
    corrected = RotorGrid(p, 100, ZPEProfile(knots, z + 0.002 * np.cos(knots)))
    shifted = RotorGrid(p, 100, ZPEProfile(knots, z + 0.02 + 0.002 * np.cos(knots)))
    np.testing.assert_allclose(corrected.effective, shifted.effective, atol=1e-15)
    np.testing.assert_allclose(corrected.offsets, [0.004, 0.0], atol=1e-15)
    for g in (bare, corrected):
        e, psi, prob, _ = solve_weighted_rotor(g, 4, [50.0], [np.zeros(2)], 1e-6)
        ds = g.length / len(g.s)
        direct = (np.eye(100) - 0.5 * np.eye(100, k=1) - 0.5 * np.eye(100, k=-1)) / ds**2
        direct[0, -1] = direct[-1, 0] = -0.5 / ds**2
        direct += np.diag(g.effective)
        np.testing.assert_allclose(psi @ direct, e[:, None] * psi, atol=1e-14)
        if g is bare:
            np.testing.assert_allclose(prob[0], [0.5, 0.5], atol=1e-11)
        else:
            assert prob[0, 0] > 0.999
    np.testing.assert_array_equal(bare.s, corrected.s)


@pytest.mark.parametrize(
    "angles,zpe",
    [
        ([0, 90, 180, 360], [1, 2, 1, 1]),
        ([0, 30, 60, 150], [1, 2, 1, 1]),
        ([0, 90, 180, 270], [1, 2, 0, 1]),
        ([0, 90, 180, 270], [1, 2, np.nan, 1]),
        ([0, 90, 180], [1, 2, 1]),
    ],
)
def test_ambiguous_or_invalid_tables_fail(angles, zpe):
    with pytest.raises(ValueError):
        ZPEProfile(np.radians(angles), zpe)


def test_qchem_jobs_units_and_verified_replay(tmp_path, monkeypatch):
    p = _potential()
    cfg = InitialConditionConfig.from_mapping(
        dict(relaxed_torsion=dict(enabled=True, sample=True, zpe_correction="qchem"))
    )
    with pytest.raises(FileNotFoundError, match="ZPE frequency"):
        qchem_profile(p, cfg, tmp_path)
    inputs = sorted((tmp_path / cfg.paths.scan_dir / "rotor_zpe").glob("*.in"))
    assert len(inputs) == len(p.path_angles)
    for phi, path in zip(p.path_angles, inputs):
        assert "jobtype freq" in path.read_text().lower()
        xyz = p.shared_path.at(phi)[0] / ANGSTROM_TO_BOHR
        # Rigidly change the printed orientation and use a known isotropic
        # mass-weighted Hessian in Q-Chem's amu units.
        xyz = np.roll(xyz, 1, axis=1) + [2.0, 4.0, 6.0]
        rows = [
            f"{i + 1} {symbol} {x} {y} {z}"
            for i, (symbol, (x, y, z)) in enumerate(zip(p.coordinates.symbols, xyz))
        ]
        h = np.eye(12) * 0.005**2 / ELECTRON_MASS_TO_AMU
        out = path.with_suffix(".out")
        out.write_text(
            "Standard Nuclear Orientation (Angstroms)\nMass\n----\n"
            + "\n".join(rows)
            + "\n----\nProjected Mass-Weighted Hessian Matrix\n"
            + "\n".join(" ".join(map(str, row)) for row in h)
            + "\nVibrational Frequencies in atomic units\n"
            + NORMAL_TERMINATION_TEXT
        )
        write_qchem_provenance(path, out)
    cfg.qchem.run_jobs = True
    monkeypatch.setattr("UMRR.zpe.run_qchem_filelist", lambda *a, **kw: pytest.fail("offline"))
    profile = qchem_profile(p, cfg, tmp_path, offline=True)
    np.testing.assert_allclose(profile.zpe, 0.0125, atol=1e-15)
    out.write_text(out.read_text() + "changed")
    with pytest.raises(FileNotFoundError, match="stale"):
        qchem_profile(p, cfg, tmp_path, offline=True)
    cfg.qchem.input_template = cfg.qchem.input_template.replace("RIMP2", "PBE")
    with pytest.raises(ValueError, match="stale"):
        qchem_profile(p, cfg, tmp_path, offline=True)


@pytest.mark.parametrize(
    "section,key",
    [
        ("qchem", "run_jobs"),
        ("relaxed_torsion", "run_qchem"),
        ("relaxed_torsion", "run_minimum_jobs"),
    ],
)
def test_quoted_false_cannot_launch_jobs(section, key):
    with pytest.raises(ValueError, match=key):
        InitialConditionConfig.from_mapping({section: {key: "false"}})


def test_preflight_stops_a_positive_table_with_a_negative_spline(tmp_path):
    from UMRR.cli import main
    from UMRR.sampler import InitialConditionGenerator

    config = tmp_path / "in.yaml"
    config.write_text(
        "relaxed_torsion: {enabled: true, sample: true, zpe_correction: file, zpe_file: zpe.dat}\n"
    )
    with pytest.raises(FileNotFoundError, match="zpe.dat"):
        main([str(config), "--check"])
    (tmp_path / "zpe.dat").write_text("0 .05\n0.1 .051\n120 .05\n240 .05\n")
    with pytest.raises(ValueError, match="interpolated"):
        InitialConditionGenerator.from_yaml(config)


def test_severe_positive_overshoot_is_detected_between_knots():
    with pytest.raises(ValueError, match="overshoot"):
        ZPEProfile(np.deg2rad([0, 0.1, 120, 240]), [0.05, 0.0502, 0.05, 0.05])
