"""Deterministic vibrational partition functions for a saved or new UM-RR model."""

import warnings
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .basin_sampler import BasinPotential
from .serialization import write_json
from .state_boundaries import boundary_diagnostics
from .vibrations import (
    KB,
    RotorGrid,
    log_transverse_factors,
    solve_weighted_rotor,
    thermal_cut,
    transverse_cuts,
)
from .zpe import frequency_inputs, load_profile


def thermal_levels(potential, config, temperatures):
    """Use the hottest temperature for the bound, check confinement at each T."""
    solver = config.schrodinger
    d = potential.coordinates.n_modes
    # Bound the missing/retained ratio in the product by (1+t)^(d+1)-1.
    tolerance = np.expm1(np.log1p(config.partition.tail_tolerance) / (d + 1))
    levels, checks = [], []
    for i in range(len(potential.models)):
        modes = []
        for m, (v, extent, mass) in enumerate(transverse_cuts(potential, i)):
            e, psi, x, kept, bound = thermal_cut(
                v,
                extent,
                mass,
                solver.grid_points,
                solver.num_states,
                KB * max(temperatures),
                tolerance,
            )
            modes.append(e[:kept])
            edge = config.internal_coordinates.boundary_probability_tolerance
            diagnostics = [
                boundary_diagnostics(e, psi, x, kept, KB * t, edge) for t in temperatures
            ]
            outside = max(r["excluded_probability_within_computed_levels"] for r in diagnostics)
            strip = max(r["thermal_boundary_probability"] for r in diagnostics)
            confined = bool(e[0] < min(v(x[0]), v(x[-1])))
            failed = [
                t
                for t, r in zip(temperatures, diagnostics, strict=True)
                if not confined
                or not r["boundary_check_passed"]
                or r["excluded_probability_within_computed_levels"] > edge
            ]
            checks.append(
                dict(
                    unique_index=i,
                    mode_index=m,
                    computed=len(e),
                    retained=kept,
                    uncomputed_over_retained_bound=bound,
                    max_excluded_population=outside,
                    max_boundary_probability=strip,
                    ground_confined=confined,
                    failed_temperatures_kelvin=failed,
                    passed=not failed,
                )
            )
        levels.append(modes)
    return levels, checks, tolerance


def _exp_or_none(log_value):
    with np.errstate(over="ignore", under="ignore"):
        value = np.exp(log_value)
    return float(value) if np.isfinite(value) and value > 0 else None


def partition_row(temperature, e_rot, probabilities, log_factors, symmetry_number):
    """Trace over j and b. The normalized probabilities contain the ds measure."""
    rot = -np.asarray(e_rot) / (KB * temperature)
    log_rot = logsumexp(rot)
    with np.errstate(divide="ignore"):
        log_contributions = logsumexp(rot[:, None] + np.log(probabilities), axis=0)
    log_weights = log_contributions + log_factors
    total = float(logsumexp(log_weights))
    log_z = total - np.log(symmetry_number)
    if not np.isfinite(log_z):
        raise ValueError("Nonfinite partition function logarithm. Check the temperature and levels")
    return dict(
        temperature_kelvin=temperature,
        log_Z_vib=float(log_z),
        Z_vib=_exp_or_none(log_z),
        log_Z_rot_full_turn=float(log_rot),
        log_transverse_factors=log_factors,
        rotor_basin_probabilities=np.exp(log_contributions - log_rot),
        basin_probabilities=np.exp(log_weights - total),
    )


def _check_rotor(potential, config):
    rotor = config.relaxed_torsion
    c = potential.coordinates
    if rotor.enabled != c.has_rotor or (
        rotor.atom_indices
        and c.has_rotor
        and list(np.asarray(c.rotor_indices) + 1) != rotor.atom_indices
    ):
        raise ValueError("Configured rotor does not match saved model")


def partition_functions(potential, config, *, profile=None, grid=None):
    """Compute the vibrational trace before any fixed-energy rejection."""
    config.validate()
    temperatures = config.partition.temperatures_kelvin
    if not temperatures:
        raise ValueError("Set partition.temperatures_kelvin to at least one positive temperature")
    _check_rotor(potential, config)
    rotor = config.relaxed_torsion
    if grid is None:
        grid = RotorGrid(potential, config.schrodinger.grid_points, profile)
    if (grid.profile is None) != (rotor.zpe_correction == "none"):
        raise ValueError("Provide the configured ZPE profile or disable the correction")
    levels, checks, tol = thermal_levels(potential, config, temperatures)
    valid = all(check["passed"] for check in checks)
    if not valid:
        warnings.warn(
            "Transverse boundary diagnostic failed. Extend the affected scans before "
            "using the partition function. See transverse_checks.",
            RuntimeWarning,
        )
    factors = [
        log_transverse_factors(
            potential.basins, levels, grid.offsets, KB * t, config.partition.equivalent_basins
        )
        for t in temperatures
    ]
    e, _, p, convergence = solve_weighted_rotor(grid, rotor.num_states, temperatures, factors, tol)
    rows = [
        partition_row(t, e, p, log_factor, config.partition.symmetry_number)
        for t, log_factor in zip(temperatures, factors, strict=True)
    ]
    for row in rows:
        row["boundary_checks_passed"] = all(
            row["temperature_kelvin"] not in check["failed_temperatures_kelvin"] for check in checks
        )
    return dict(
        energy_reference="Lowest electronic scan point, including transverse ground energy once",
        electronic_reference_hartree=potential.reference_energy,
        symmetry_number=config.partition.symmetry_number,
        equivalent_basins=config.partition.equivalent_basins,
        grid_points=config.schrodinger.grid_points,
        zpe_correction=rotor.zpe_correction,
        **grid.metadata(),
        basins=potential.basins,
        rotor_energies_hartree=e,
        rotor_state_basin_probabilities=p,
        transverse_energies_hartree=levels,
        rotor_convergence=convergence,
        transverse_checks=checks,
        uncomputed_over_retained_bound=config.partition.tail_tolerance,
        bound_scope="Uncomputed levels on these finite grids only. Check confinement, grid spacing and scan extent separately.",
        boundary_checks_passed=valid,
        results=rows,
    )


def write_partition(directory, potential, config, **options):
    result = partition_functions(potential, config, **options)
    output = Path(directory) / "partition_functions.json"
    write_json(output, result, indent=2)
    return output


def from_saved_model(config, base_dir, *, prepare_zpe=False):
    """Post-process local archives only, regardless of electronic job flags."""
    directory = Path(base_dir) / config.paths.output_dir
    potential = BasinPotential.load(directory)
    _check_rotor(potential, config)
    if prepare_zpe:
        filelist, _ = frequency_inputs(potential, config, base_dir)
        return filelist
    profile = load_profile(potential, config, base_dir, offline=True)
    return write_partition(directory, potential, config, profile=profile)
