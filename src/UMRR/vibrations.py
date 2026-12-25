"""The common one-dimensional Hamiltonians for sampling and thermal traces."""

import warnings

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.special import logsumexp

from .constants import BOLTZMANN_EV_PER_K, HARTREE_TO_EV
from .internal_coordinates import TWOPI
from .rotor_states import solve_thermal_rotor_states
from .rotors import periodic_second_derivative_matrix
from .schrodinger import solve_schrodinger_1d

KB = BOLTZMANN_EV_PER_K / HARTREE_TO_EV


def thermal_cut(v, extent, mass, grid_points, minimum_states, kT, tolerance):
    """Grow each transverse spectrum until the uncomputed thermal tail is small.

    Zero ghost values give the discrete sine eigenvalues below. Adding min(V)
    gives lower bounds on the ordered eigenvalues of the full grid Hamiltonian.
    The denominator counts only the levels retained by the paper's edge rule.
    """
    count = minimum_states
    while True:
        energies, psi, x = solve_schrodinger_1d(
            v, extent, mass, grid_points=grid_points, num_states=count
        )
        limit = min(v(x[0]), v(x[-1]))
        kept = int(np.count_nonzero(energies < limit)) or count
        k = np.arange(count + 1, grid_points + 1)
        lower = (
            np.min(v(x))
            + (2 / mass) * (np.sin(np.pi * k / (2 * (grid_points + 1))) / (x[1] - x[0])) ** 2
        )
        lower = np.maximum(energies[-1] - 1e-10, lower)
        log_ratio = logsumexp(-(lower - energies[0]) / kT) - logsumexp(
            -(energies[:kept] - energies[0]) / kT
        )
        if log_ratio <= np.log(tolerance):
            return energies, psi, x, kept, float(np.exp(log_ratio))
        if count == grid_points - 1:
            raise RuntimeError("Increase schrodinger.grid_points for the transverse partition sum")
        count = min(2 * count, grid_points - 1)


def transverse_cuts(potential, unique):
    """Return the cuts and their actual reference metric, including rounding."""
    c = potential.local_coordinates[unique]
    model = potential.models[unique]
    phi = model.angles[0]
    # Old archives have no hashes and might have been assembled by hand.
    candidates = [
        k
        for k, r in enumerate(potential.basins)
        if r["unique_index"] == unique and r["permutation"] == list(range(len(c.symbols)))
    ]
    if len(candidates) != 1:
        raise ValueError(f"Minimum {unique} needs exactly one identity basin")
    b = candidates[0]
    delta = float(phi) - potential.basins[b]["minimum_angle"]
    if not np.isfinite(delta) or abs((delta + np.pi) % TWOPI - np.pi) > 1e-7:
        raise ValueError(f"Reference angle mismatch in minimum_{unique:03d}.npz")
    chart = potential.charts[b]
    x = chart.geometry(phi, np.zeros(c.n_modes))
    masses = np.diag(chart.mass_metric(x))[int(c.has_rotor) :]
    if not np.all(np.isfinite(masses) & (masses > 0)):
        raise ValueError("Invalid transverse effective masses")
    for m, mass in enumerate(masses):
        yield model.one_mode(phi, m), model.grids[m], mass


class RotorGrid:
    """One physical turn, sampled at equal mass-weighted arc length."""

    def __init__(self, potential, grid_points, profile=None):
        self.profile = profile
        self.offsets = np.zeros(len(potential.basins))
        self.length = 0.0
        c = potential.coordinates
        if not c.has_rotor:
            if profile is not None:
                raise ValueError("A ZPE profile requires a rotor")
            return
        angular = np.linspace(0, TWOPI, 721)
        metric = np.array(
            [c.mass_metric(potential.shared_path.at(float(phi))[0])[0, 0] for phi in angular]
        )
        if not np.all(np.isfinite(metric) & (metric > 0)):
            raise ValueError("The torsional inertia must be finite and positive")
        self.ds_dphi = PchipInterpolator(angular, np.sqrt(metric))
        path = np.r_[0.0, cumulative_trapezoid(np.sqrt(metric), angular)]
        self.length = float(path[-1])
        self.s_to_phi = PchipInterpolator(path, angular)
        self.s = np.linspace(0, self.length, grid_points, endpoint=False)
        self.phi = self.s_to_phi(self.s)
        self.electronic = np.array([potential.reference_path_energy(a) for a in self.phi])
        self.effective = self.electronic.copy()
        if profile is not None:
            self.effective += profile.delta(self.phi)
            # The local anharmonic levels already include the transverse ground
            # energy. Remove the profile contribution at the local reference.
            self.offsets = profile.delta([b["minimum_angle"] for b in potential.basins])

        # Invert the very same map used by the sampler at the electronic barriers.
        edges = [
            brentq(lambda s: self.s_to_phi(s) - a, 0, self.length)
            for a in potential.boundaries
            if 0 < a < TWOPI
        ]
        self.quadrature = BasinQuadrature(
            self.s, self.length, edges, self.s_to_phi, potential.boundaries
        )

    def metadata(self):
        return dict(
            transverse_zpe_profile=None if self.profile is None else self.profile.to_dict(),
            subtracted_basin_offsets_hartree=self.offsets,
        )


class BasinQuadrature:
    """Split periodic trapezoids at basin boundaries, including the seam.

    The mass in a whole interval is ds*(rho_i + rho_{i+1})/2. Within an
    interval the CDF is linear, exactly as in the paper's inverse-CDF draws.
    """

    def __init__(self, s, length, boundaries_s, s_to_phi, boundaries_phi):
        self.edges = np.unique(np.r_[s, length, boundaries_s])
        mid = self.edges[:-1] + np.diff(self.edges) / 2
        self.cell = np.searchsorted(s, mid, side="right") - 1
        self.nbasins = len(boundaries_phi)
        self.owner = (
            np.searchsorted(boundaries_phi, s_to_phi(mid), side="right") - 1
        ) % self.nbasins

    def probabilities(self, psi):
        rho = np.abs(psi) ** 2
        cell_density = (rho + np.roll(rho, -1, axis=1)) * 0.5
        mass = cell_density[:, self.cell] * np.diff(self.edges)
        return mass / mass.sum(axis=1, keepdims=True)

    def basin_probabilities(self, psi):
        mass = self.probabilities(psi)
        return np.column_stack([mass[:, self.owner == i].sum(axis=1) for i in range(self.nbasins)])

    def weighted_cdfs(self, psi, log_factors):
        """Joint proposal P(j,s) proportional to exp(-beta E_j) rho_j(s) Z_b."""
        mass = self.probabilities(psi)
        with np.errstate(divide="ignore"):
            log_mass = np.log(mass) + log_factors[self.owner]
        log_total = logsumexp(log_mass, axis=1)
        cdf = np.cumsum(np.exp(log_mass - log_total[:, None]), axis=1)
        cdf /= cdf[:, -1:]
        return log_total, np.column_stack((np.zeros(len(psi)), cdf))


def log_transverse_factors(basins, levels, offsets, kT, equivalent_basins=()):
    """Log of each basin's product of local state sums, counted exactly once."""
    per_minimum = [sum(logsumexp(-eps / kT) for eps in modes) for modes in levels]
    factors = np.array([per_minimum[b["unique_index"]] for b in basins]) + offsets / kT
    # For declared symmetry partners, average residual transverse free
    # energies, not individual modes. This requires no mode matching.
    for group in equivalent_basins:
        if min(group) < 1 or max(group) > len(basins):
            raise ValueError("Equivalent basin index outside this model")
        indices = np.asarray(group) - 1
        factors[indices] = factors[indices].mean()
    return factors


def _refine_tails(grid, energies, psi):
    """Suppress eigensolver noise before amplifying weakly populated wells.

    Filter with Im[delta (H - E - i delta)^-1]. This maps the desired
    eigenvector to itself and contracts every contaminating component by
    delta^2 / ((E_other - E)^2 + delta^2). The imaginary shift avoids poles
    even within a nearly degenerate group. Never clip small probabilities.
    """
    n = len(grid.s)
    ds = grid.length / n
    kinetic = (-0.5 / ds**2) * periodic_second_derivative_matrix(n)
    width = np.sqrt(np.finfo(float).eps) * max(1.0, np.ptp(grid.effective) + 2 / ds**2)
    previous = np.empty_like(psi)
    for i, energy in enumerate(energies):
        shifted = kinetic + diags(grid.effective - energy - 1j * width)
        lu = splu(shifted.tocsc())
        for iteration in range(8):
            if iteration == 4:
                previous[i] = psi[i]
            u = lu.solve(psi[i]).imag
            psi[i] = u / (np.sqrt(ds) * np.linalg.norm(u))
    # An unreliable population must never be advertised as converged just
    # because the omitted *levels* are unimportant.
    if not np.allclose(ds * (psi @ psi.T), np.eye(len(psi)), rtol=0, atol=1e-8):
        raise RuntimeError("Low-temperature rotor refinement lost orthogonality")
    return grid.quadrature.basin_probabilities(previous)


def _log_trace(e, p, log_factor, kT):
    with np.errstate(divide="ignore"):
        return logsumexp(np.log(p) + log_factor - (e[:, None] - e[0]) / kT, axis=0)


def _check_small_overlaps(e, p, temperatures, factors):
    """Detect when the factorization itself relies on a tiny tunnelling tail."""
    fractions = []
    with np.errstate(divide="ignore"):
        for temp, f in zip(temperatures, factors, strict=True):
            log_w = np.log(p) + f - (e[:, None] - e[0]) / (KB * temp)
            fraction = np.exp(log_w[p < 1e-8] - logsumexp(log_w)).sum()
            fractions.append(float(fraction))
            if fraction > 0.01:
                warnings.warn(
                    f"At {temp:g} K, {fraction:.2%} of the thermal weight comes from "
                    "rotor-state basin probabilities below 1e-8. Check the validity of "
                    "the factorized rotor and transverse treatment.",
                    RuntimeWarning,
                )
    return fractions


def solve_weighted_rotor(grid, minimum_states, temperatures, factors, tolerance):
    """Certify the rotor tail *after* applying the transverse partition factors.

    The maximum basin factor bounds the factor for any missing rotor state.
    Start at the hottest temperature and check the weighted ratio at every
    requested temperature, because basin factors are temperature specific.
    """
    if grid.length == 0:
        return np.zeros(1), None, np.ones((1, 1)), dict(weighted_tail_bound=0.0)
    # If one basin could magnify machine precision beyond the requested
    # accuracy, check its contribution with refined eigenvectors.
    refine = any(np.ptp(f) > np.log(tolerance / np.finfo(float).eps) for f in factors)
    requested = minimum_states
    n = len(grid.s)
    while True:
        e, psi, info = solve_thermal_rotor_states(
            grid.effective,
            grid.length,
            num_states=requested,
            temperature_kelvin=max(temperatures),
            population_tail_tolerance=tolerance,
        )
        previous = _refine_tails(grid, e, psi) if refine else None
        info["wavefunction_tails_refined"] = refine
        p = grid.quadrature.basin_probabilities(psi)
        # Bound the unknown sum directly in log space, even if the bare
        # probability would underflow at low T. Min-max theorem on this grid.
        k = np.arange(len(e), n)
        lower = np.maximum(
            e[-1] - 1e-8,
            grid.effective.min() + 2 * (np.sin(np.pi * ((k + 1) // 2) / n) * n / grid.length) ** 2,
        )
        worst = -np.inf
        for temp, log_factor in zip(temperatures, factors, strict=True):
            kT = KB * temp
            retained = logsumexp(_log_trace(e, p, log_factor, kT))
            omitted = logsumexp(-(lower - e[0]) / kT) + np.max(log_factor)
            worst = max(worst, omitted - retained)
        if worst <= np.log(tolerance):
            if refine:
                for temp, f in zip(temperatures, factors, strict=True):
                    now = _log_trace(e, p, f, KB * temp)
                    before = _log_trace(e, previous, f, KB * temp)
                    norm = logsumexp(now)
                    change = np.sum(np.abs(np.exp(now - norm) - np.exp(before - norm)))
                    if not np.isfinite(change) or change > tolerance or np.max(f) - norm > 700:
                        raise RuntimeError(
                            "Cannot resolve the low-temperature weighted basin populations"
                        )
            info["weighted_tail_bound"] = float(np.exp(worst))
            info["small_overlap_weight_by_temperature"] = _check_small_overlaps(
                e, p, temperatures, factors
            )
            return e, psi, p, info
        requested = min(n - 1, max(len(e) + 4, 2 * len(e)))
        if requested <= len(e):
            raise RuntimeError("Increase the rotor grid to converge the weighted partition sum")
