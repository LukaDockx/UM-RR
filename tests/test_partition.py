"""Closed-form limits, explicit finite traces and a saved-model replay."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import eigvalsh_tridiagonal
from scipy.special import logsumexp

from UMRR.basin_sampler import BasinPotential, BasinSampler
from UMRR.cli import main
from UMRR.config import InitialConditionConfig
from UMRR.direct_coordinates import DirectInternalCoordinateMap
from UMRR.internal_sampler import InternalPotential
from UMRR.partition import partition_row
from UMRR.vibrations import (
    KB,
    BasinQuadrature,
    log_transverse_factors,
    solve_weighted_rotor,
    thermal_cut,
)

TAU = 2 * np.pi


def test_explicit_sum_over_delocalized_states_and_inequivalent_basins():
    kT = KB * 300
    energies = np.array([0, 0.0007])
    weights = np.array([[0.1, 0.9], [0.55, 0.45]])
    basins = [dict(unique_index=1), dict(unique_index=0)]
    levels = [
        [np.array([0.001, 0.003]), np.array([0.002, 0.004])],
        [np.array([0.0005, 0.0025]), np.array([0.0009, 0.006])],
    ]
    offsets = np.array([0.0003, 0.0001])
    factors = log_transverse_factors(basins, levels, offsets, kT)
    got = partition_row(300, energies, weights, factors, 1)
    direct = np.zeros(2)
    for b, rec in enumerate(basins):
        a, c = levels[rec["unique_index"]]
        direct[b] = sum(
            weights[j, b] * np.exp(-(e + x + y - offsets[b]) / kT)
            for j, e in enumerate(energies)
            for x in a
            for y in c
        )
    assert got["Z_vib"] == pytest.approx(direct.sum(), rel=1e-13)
    np.testing.assert_allclose(got["basin_probabilities"], direct / direct.sum())
    assert not np.allclose(got["rotor_basin_probabilities"], got["basin_probabilities"])
    # Declared symmetry only. Average free energies, leaving rotor populations intact.
    shared = log_transverse_factors(basins, levels, offsets, kT, [[1, 2]])
    np.testing.assert_allclose(shared, factors.mean())
    equal = partition_row(300, energies, weights, shared, 1)
    np.testing.assert_allclose(equal["basin_probabilities"], got["rotor_basin_probabilities"])


def test_repeated_wells_do_not_multiply_the_full_turn_trace():
    c = np.arange(21)
    energies = c**2 * 0.0001
    eps = np.array([0.01, 0.02])
    factors = log_transverse_factors([dict(unique_index=0)] * 3, [[eps]], np.zeros(3), KB * 300)
    p = np.tile([0.1, 0.6, 0.3], (len(c), 1))
    got = partition_row(300, energies, p, factors, 3)
    direct = np.exp(-energies / (KB * 300)).sum() * np.exp(-eps / (KB * 300)).sum() / 3
    assert got["Z_vib"] == pytest.approx(direct, rel=1e-13)
    np.testing.assert_allclose(got["basin_probabilities"], p[0])
    cold = partition_row(0.1, energies, p, np.full(3, -9000.0), 1)
    assert cold["Z_vib"] is None
    assert cold["log_Z_vib"] == pytest.approx(-9000.0)


def test_quadrature_uses_path_length_not_angle_and_splits_seam():
    grid = np.linspace(0, 10, 13, endpoint=False)
    bounds = np.array([1.14, 3.37, 5.15])

    def s_to_phi(s):
        return TAU * (s / 10) ** 2

    q = BasinQuadrature(grid, 10, bounds, s_to_phi, s_to_phi(bounds))
    psi = np.stack([np.ones_like(grid), np.sin(TAU * grid / 10)])
    expected = np.diff(np.r_[bounds, bounds[0] + 10]) / 10
    p = q.basin_probabilities(psi)
    np.testing.assert_allclose(p[0], expected, atol=1e-15)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    # Verify both the within-state CDF and change in marginal level weights.
    factors = np.log([2, 5, 1])
    log_total, cdf = q.weighted_cdfs(psi, factors)
    np.testing.assert_allclose(np.exp(log_total), p @ np.exp(factors))
    for b in range(3):
        np.testing.assert_allclose(
            np.diff(cdf)[:, q.owner == b].sum(axis=1), p[:, b] * np.exp(factors[b] - log_total)
        )


def test_discrete_free_rotor_trace_and_degenerate_multiplets():
    n, length, temp = 121, 220, 395.0
    s = np.arange(n) * length / n
    g = SimpleNamespace(
        s=s,
        effective=np.zeros(n),
        length=length,
        quadrature=BasinQuadrature(s, length, [], lambda x: TAU * x / length, [0.0]),
    )
    e, _, p, info = solve_weighted_rotor(g, 1, [temp], [np.zeros(1)], 1e-8)
    assert len(e) % 2 == 1 and len(e) > 1
    exact = 2 * np.sin(np.pi * np.arange(n) / n) ** 2 / (length / n) ** 2
    reference = logsumexp(-exact / (KB * temp))
    row = partition_row(temp, e, p, np.zeros(1), 1)
    assert abs(row["log_Z_vib"] - reference) < info["weighted_tail_bound"] + 1e-12
    assert info["weighted_tail_bound"] <= 1e-8


def test_transverse_tail_bound_and_analytic_harmonic_limit():
    omega = 0.001
    kT = KB * 300

    def spring(x):
        return 0.5 * (omega * x) ** 2

    errors = []
    for n in (512, 1024):
        e, _, x, kept, bound = thermal_cut(spring, [-320, 320], 1, n, 1, kT, 1e-8)
        assert 1 < kept <= len(e)
        scale = 1 / (x[1] - x[0]) ** 2
        full = eigvalsh_tridiagonal(spring(x) + scale, np.full(n - 1, -scale / 2))
        z = np.exp(-e[:kept] / kT).sum()
        assert np.exp(-full[len(e) :] / kT).sum() / z <= bound + 1e-13
        analytic = 1 / (2 * np.sinh(omega / (2 * kT)))
        errors.append(z / analytic - 1)
    # The three-point FD error falls as dx squared. Check the continuum limit.
    assert errors[0] / errors[1] == pytest.approx((1023 / 511) ** 2, rel=0.002)
    assert abs((4 * errors[1] - errors[0]) / 3) < 5e-7


@pytest.mark.parametrize(
    "partition",
    [
        {"temperatures_kelvin": [0]},
        {"temperatures_kelvin": [float("nan")]},
        {"temperatures_kelvin": [True]},
        {"symmetry_number": 0},
        {"tail_tolerance": 1.0},
        {"equivalent_basins": [[1, 1]]},
        {"equivalent_basins": [[1, 2], [3, 2]]},
    ],
)
def test_bad_settings(partition):
    with pytest.raises(ValueError):
        InitialConditionConfig.from_mapping(
            dict(partition=partition, relaxed_torsion=dict(enabled=True, sample=True))
        )


def test_rotor_free_limit_and_offline_cli(tmp_path, monkeypatch):
    c = DirectInternalCoordinateMap(
        ["O", "H", "H"],
        [29157.0, 1837.0, 1837.0],
        [[0.0, 0.0, 0.0], [1.7, 0.0, 0.0], [-0.45, 1.65, 0.0]],
        np.eye(9) * 1e-4,
    )
    grid = np.linspace(-70, 70, 17)
    model = InternalPotential(c, [0], [grid] * 3, [[0.5e-4 * grid**2] * 3], [-75.0])
    p = BasinPotential(
        c,
        [c],
        [model],
        [dict(unique_index=0, permutation=[0, 1, 2], minimum_angle=0.0, left_angle=0.0)],
        [0],
        [-75.0],
    )
    folder = tmp_path / "generated"
    p.save(folder)
    cfg = tmp_path / "in.yml"
    cfg.write_text(
        "partition: {temperatures_kelvin: [298.15, 500]}\n"
        "schrodinger: {grid_points: 400, num_states: 3}\nqchem: {run_jobs: true}\n"
    )
    monkeypatch.setattr(
        "UMRR.cli.InitialConditionGenerator", lambda *a, **kw: pytest.fail("electronic jobs")
    )
    assert main([str(cfg), "--partition-only"]) == 0
    r = json.loads((folder / "partition_functions.json").read_text())
    assert r["boundary_checks_passed"]
    for row in r["results"]:
        kT = KB * row["temperature_kelvin"]
        assert row["basin_probabilities"] == [1.0]
        assert row["log_Z_vib"] == pytest.approx(
            sum(logsumexp(-np.array(e) / kT) for e in r["transverse_energies_hartree"][0]),
            abs=1e-13,
        )
        assert row["log_Z_vib"] == pytest.approx(-3 * np.log(2 * np.sinh(0.005 / kT)), abs=0.003)
    assert not (folder / "initial_conditions.json").exists()


def _test_model():
    # Real internal-coordinate definition with analytic transverse potentials.
    case = json.loads((Path(__file__).parent / "data/internal_coordinate_cases.json").read_text())
    c = DirectInternalCoordinateMap(**case["methanol_rotor_projected"])
    grid = np.linspace(-80, 80, 17)
    records = [
        dict(
            unique_index=i,
            minimum_angle=a,
            left_angle=a - 0.5 * np.pi,
            permutation=list(range(len(c.symbols))),
        )
        for i, a in enumerate([np.pi / 2, 3 * np.pi / 2])
    ]
    models = [
        InternalPotential(
            c,
            [r["minimum_angle"]],
            [grid] * c.n_modes,
            [[0.5 * (0.01 * grid) ** 2] * c.n_modes],
            [-115.0],
        )
        for r in records
    ]
    return BasinPotential(
        c,
        [c, c],
        models,
        records,
        c.path_angles,
        -115 + 0.001 * np.cos(c.path_angles) ** 2,
        complete_symmetry=True,
    )


def test_end_to_end_zpe_proposals_and_energy_accounting(tmp_path):
    pot = _test_model()
    angles = np.arange(0, 360, 30)
    zpe = 0.05 + 0.0003 * np.sin(np.radians(angles))
    np.savetxt(tmp_path / "path.dat", np.column_stack([angles, zpe]))
    cfg = InitialConditionConfig.from_mapping(
        dict(
            sampling=dict(num_samples=10, temperature_kelvin=300, basin_weighting="partition"),
            schrodinger=dict(grid_points=160, num_states=3),
            relaxed_torsion=dict(
                enabled=True, sample=True, zpe_correction="file", zpe_file="path.dat"
            ),
            partition=dict(temperatures_kelvin=[300]),
        )
    )
    g = SimpleNamespace(
        config=cfg,
        numpy_rng=np.random.default_rng(52),
        scan_dir=tmp_path,
        output_dir=tmp_path,
        base_dir=tmp_path,
        _log=lambda msg: None,
    )
    sampler = BasinSampler(g)
    sampler.potential, sampler.coordinates = pot, pot.coordinates
    sampler.local_coordinates = pot.local_coordinates
    sampler.prepare_quantum_priors()
    r = json.loads((tmp_path / "partition_functions.json").read_text())
    np.testing.assert_allclose(r["subtracted_basin_offsets_hartree"], [0.0006, 0], atol=1e-14)
    assert (
        abs(
            r["results"][0]["rotor_basin_probabilities"][0]
            - r["results"][0]["basin_probabilities"][0]
        )
        > 0.05
    )
    cdf_mass = np.diff(sampler.rotor_cdfs) @ (sampler.rotor_grid.quadrature.owner == 0)
    assert sampler.rotor_probabilities @ cdf_mass == pytest.approx(
        r["results"][0]["basin_probabilities"][0], abs=1e-12
    )
    result = sampler.sample()
    np.testing.assert_allclose(
        result.potential_energies_hartree + result.kinetic_energies_hartree,
        result.target_energies_hartree,
        rtol=0,
        atol=3e-14,
    )
    records = result.large_amplitude_samples
    for rec, target in zip(records, result.target_energies_hartree):
        b = rec["basin_index"]
        vib = sum(
            m["energies"][i] for i, m in zip(rec["proposal_quantum_numbers"], sampler.priors[b])
        )
        assert target - pot.reference_energy == pytest.approx(
            sampler.rotor_energies[rec["rotor_state"]] + vib - (0.0006 if b == 0 else 0), abs=3e-14
        )


def test_mismatched_saved_curves_rejected_with_and_without_sidecar(tmp_path):
    p = _test_model()
    p.save(tmp_path)
    a, b = [tmp_path / f"minimum_{i:03d}.npz" for i in range(2)]
    a.write_bytes(b.read_bytes())
    with pytest.raises(ValueError, match="basin_files"):
        BasinPotential.load(tmp_path)
    (tmp_path / "basin_files.json").unlink()
    from UMRR.vibrations import transverse_cuts

    with pytest.raises(ValueError, match="Reference angle"):
        list(transverse_cuts(BasinPotential.load(tmp_path), 0))


@pytest.mark.parametrize("size", [400, 404])
def test_low_temperature_leakage_against_positive_heat_kernel(size):
    # One well has an exponentially small tail. A strong transverse
    # preference can amplify eigensolver roundoff into a spurious population.
    length = 2000.0
    s = np.arange(size) * length / size
    phi = s * TAU / length
    v = 0.02 * np.sin(phi) ** 2 + 0.0025 * (1 - np.cos(phi))
    barriers = np.array([np.pi / 2, 3 * np.pi / 2])
    q = BasinQuadrature(s, length, barriers * length / TAU, lambda x: TAU * x / length, barriers)
    grid = SimpleNamespace(length=length, s=s, effective=v, quadrature=q)
    kT = KB * 15
    f = np.array([0.004, 0]) / kT
    e, psi, p, info = solve_weighted_rotor(grid, 1, [15], [f], 1e-6)
    assert info["wavefunction_tails_refined"]
    actual = partition_row(15, e, p, f, 1)
    # The periodic heat kernel exp(-H/kT) has nonnegative entries. A uniform
    # shift and Taylor expansion followed by squaring avoid cancellation.
    eye = np.eye(size)
    h = (eye - 0.5 * (np.roll(eye, 1, axis=0) + np.roll(eye, -1, axis=0))) * (
        size / length
    ) ** 2 + np.diag(v)
    scale = h.diagonal().max()
    a = (eye * scale - h) / (kT * 2**14)
    kernel = term = eye
    for k in range(1, 20):
        term = term @ a / k
        kernel = kernel + term
    log_norm = -scale / kT
    for i in range(14):
        kernel = kernel @ kernel
        norm = np.max(kernel)
        kernel /= norm
        log_norm += np.log(norm) * (2 ** (13 - i))
    diagonal = np.diag(kernel)
    left, right = size // 4, 3 * size // 4
    high = 0.5 * (diagonal[left] + diagonal[right]) + diagonal[left + 1 : right].sum()
    exact = np.array([high * np.exp(f[0]), diagonal.sum() - high])
    assert actual["log_Z_vib"] == pytest.approx(log_norm + np.log(exact.sum()), abs=1e-9)
    np.testing.assert_allclose(actual["basin_probabilities"], exact / exact.sum(), rtol=1e-6)


def test_tail_dominance_is_reported_even_when_numerically_resolved():
    from UMRR.vibrations import _check_small_overlaps

    with pytest.warns(RuntimeWarning, match="factorized"):
        fractions = _check_small_overlaps(
            np.zeros(1), np.array([[1e-25, 1.0]]), [10.0], [np.array([85.0, 0.0])]
        )
    assert fractions[0] > 0.99


def test_prepare_from_saved_model_never_dispatches_even_with_jobs_enabled(tmp_path, monkeypatch):
    model = _test_model()
    model.save(tmp_path / "generated")
    monkeypatch.setattr("UMRR.zpe.run_qchem_filelist", lambda *a, **kw: pytest.fail("ran jobs"))
    path = tmp_path / "input.yaml"
    path.write_text(
        "relaxed_torsion: {enabled: true, sample: true, zpe_correction: qchem}\n"
        "qchem: {run_jobs: true}\n"
    )
    assert main([str(path), "--prepare-zpe"]) == 0
    directory = tmp_path / "qchem_scan" / "rotor_zpe"
    assert len((directory / "jobs.txt").read_text().splitlines()) == len(model.path_angles)
    assert not list(directory.glob("*.out"))
