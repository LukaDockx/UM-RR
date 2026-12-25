"""Vibrationally adiabatic correction along the electronic torsional path."""

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .constants import ANGSTROM_TO_BOHR, ELECTRON_MASS_TO_AMU, WAVENUMBER_TO_HARTREE
from .internal_coordinates import TWOPI
from .qchem_io import (
    generate_qchem_input_text,
    internal_coordinate_basis,
    parse_projected_mass_weighted_hessian,
    parse_standard_orientation_angstrom,
    qchem_template_with_jobtype,
)
from .qchem_runner import qchem_output_matches_input, run_qchem_filelist
from .relaxed_torsion import kabsch_align


class ZPEProfile:
    """Spline of the sum of transverse zero-point energies, in hartree."""

    def __init__(self, angles_rad, zpe_hartree):
        angles = np.asarray(angles_rad, float) % TWOPI
        zpe = np.asarray(zpe_hartree, float)
        if (
            angles.ndim != 1
            or angles.shape != zpe.shape
            or len(zpe) < 4
            or not np.isfinite(angles).all()
            or not np.isfinite(zpe).all()
            or np.any(zpe <= 0)
        ):
            raise ValueError("Supply at least four finite angles and positive transverse ZPEs")
        order = np.argsort(angles)
        self.angles = angles[order]
        self.zpe = zpe[order]
        gaps = np.diff(np.r_[self.angles, self.angles[0] + TWOPI])
        if np.min(gaps) < 1e-7 or np.max(gaps) >= np.pi:
            raise ValueError("ZPE angles must be distinct modulo 360 degrees and cover a full turn")
        self.reference = float(self.zpe.min())
        # Shift before interpolating. A constant profile is exactly zero here.
        self.delta = CubicSpline(
            np.r_[self.angles, self.angles[0] + TWOPI],
            np.r_[self.zpe, self.zpe[0]] - self.reference,
            bc_type="periodic",
        )
        # Near-duplicate knots can send even a positive table below zero.
        # On flat intervals SciPy also returns a NaN root, which we skip.
        roots = self.delta.derivative().roots(extrapolate=False)
        extrema = self.reference + self.delta(roots[np.isfinite(roots)])
        if not np.isfinite(extrema).all() or np.any(extrema <= 0):
            raise ValueError("Nonpositive interpolated transverse ZPE. Check knot spacing")
        span = np.ptp(self.zpe)
        if np.any(extrema < self.reference - span) or np.any(extrema > self.zpe.max() + span):
            raise ValueError(
                "ZPE spline overshoots by more than the knot range. Check knot spacing"
            )

    @classmethod
    def from_file(cls, path):
        rows = np.loadtxt(path, ndmin=2)
        if rows.shape[1] != 2:
            raise ValueError("Expected two columns: angle_deg zpe_hartree")
        return cls(np.deg2rad(rows[:, 0]), rows[:, 1])

    def to_dict(self):
        return dict(angles_rad=self.angles, zpe_hartree=self.zpe, reference_hartree=self.reference)


def transverse_frequencies(geometry_bohr, masses, rotor, hessian_mw, slope):
    """Constrained harmonic frequencies in atomic units at a relaxed geometry.

    At constrained stationarity grad V = slope * grad phi, where slope is
    dV_relaxed/dphi. The Hessian of V along a fixed-phi displacement thus
    includes -slope * Hess(phi). Differentiate the continuous dihedral gradient
    (never a wrapped angle) in the same Cartesian orientation as the Hessian.
    """
    x = np.asarray(geometry_bohr, float)
    h = np.asarray(hessian_mw, float)
    if (
        h.shape != (x.size, x.size)
        or not np.isfinite(h).all()
        or not np.isfinite(slope)
        or not np.allclose(h, h.T, atol=1e-10, rtol=1e-6)
    ):
        raise ValueError("Expected a finite symmetric mass-weighted Hessian and a finite slope")
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    basis = internal_coordinate_basis(
        x, masses, excluded_directions_mass_weighted=rotor.derivative(x).ravel() / sqrt_m
    )
    if basis.shape[1] != x.size - 7:
        raise ValueError("A nonlinear molecule with one regular dihedral is required")
    if slope:
        steps = (1e-4 * np.eye(x.size)).reshape(-1, *x.shape)
        curvature = np.array(
            [
                (rotor.derivative(x + step) - rotor.derivative(x - step)).ravel() / 2e-4
                for step in steps
            ]
        )
        h = h - slope * curvature / np.outer(sqrt_m, sqrt_m)
    values = np.linalg.eigvalsh(basis.T @ ((h + h.T) * 0.5) @ basis)
    if np.min(values) <= 0:
        lowest = -np.sqrt(-np.min(values)) / WAVENUMBER_TO_HARTREE
        raise ValueError(f"Unstable transverse mode ({lowest:.2f} cm^-1). Check the relaxed path")
    return np.sqrt(values)


def frequency_inputs(potential, config, base_dir, *, offline=False):
    """Write or verify the Hessian inputs without ever dispatching jobs."""
    c = potential.coordinates
    if not c.has_rotor or config.relaxed_torsion.zpe_correction != "qchem":
        raise ValueError("Preparing path Hessians requires a rotor and zpe_correction: qchem")
    qc = config.qchem
    directory = Path(base_dir) / config.paths.scan_dir / "rotor_zpe"
    template = qchem_template_with_jobtype(qc.input_template, "freq", extra_rem={"VIBMAN_PRINT": 4})
    if not offline:
        directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, phi in enumerate(potential.path_angles):
        x = potential.shared_path.at(float(phi))[0] / ANGSTROM_TO_BOHR
        path = directory / f"point_{i:04d}.in"
        text = generate_qchem_input_text(
            x, c.symbols, charge=qc.charge, multiplicity=qc.multiplicity, template=template
        )
        if offline:
            if not path.exists() or path.read_text() != text:
                raise ValueError(f"Missing or stale ZPE input {path}")
        else:
            path.write_text(text)
        jobs.append(path)
    filelist = directory / "jobs.txt"
    if not offline:
        filelist.write_text("".join(f"{path.resolve()}\n" for path in jobs))
    return filelist, jobs


def qchem_profile(potential, config, base_dir, *, offline=False):
    """One frequency job per distinct electronic knot. Offline mode only reads."""
    c = potential.coordinates
    qc = config.qchem
    filelist, jobs = frequency_inputs(potential, config, base_dir, offline=offline)
    if not offline and qc.run_jobs:
        run_qchem_filelist(
            filelist,
            processes=qc.num_processors,
            command_template=qc.command_template,
            skip_existing_outputs=qc.skip_existing_outputs,
            skip_failed_jobs=False,
        )
    zpe = []
    for phi, path in zip(potential.path_angles, jobs):
        out = path.with_suffix(".out")
        if not qchem_output_matches_input(path, out):
            raise FileNotFoundError(
                f"Missing or stale ZPE frequency output {out}. Check {filelist}"
            )
        xyz, symbols = parse_standard_orientation_angstrom(out)
        xyz *= ANGSTROM_TO_BOHR
        expected = potential.shared_path.at(float(phi))[0]
        if symbols != list(c.symbols) or not np.allclose(
            kabsch_align(xyz, expected, c.masses), expected, rtol=0, atol=2e-5
        ):
            raise ValueError(f"ZPE geometry or atom order mismatch in {out}")
        h = parse_projected_mass_weighted_hessian(out, len(symbols)) * ELECTRON_MASS_TO_AMU
        try:
            omega = transverse_frequencies(
                xyz, c.masses, c.rotor, h, float(potential.path_potential(phi, 1))
            )
        except ValueError as error:
            raise ValueError(f"{out}: {error}") from error
        zpe.append(0.5 * omega.sum())
    return ZPEProfile(potential.path_angles, zpe)


def load_profile(potential, config, base_dir, *, offline=False):
    settings = config.relaxed_torsion
    if settings.zpe_correction == "none":
        return None
    if not potential.coordinates.has_rotor:
        raise ValueError("Path ZPE requires a rotor")
    if settings.zpe_correction == "file":
        return config.check_zpe_file(base_dir)
    return qchem_profile(potential, config, base_dir, offline=offline)
