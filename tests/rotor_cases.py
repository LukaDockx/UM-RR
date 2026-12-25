"""Construct idealized rotors for coordinate tests using only bond geometry."""

import numpy as np

from UMRR.constants import ANGSTROM_TO_BOHR
from UMRR.qchem_io import mass_matrix_electron_masses


def rotor_case(name, minimum=0):
    # The central bond lies on the x axis. List substituents on each end
    # in atom order, with approximately tetrahedral bond angles.
    left, right, length, first, second = {
        "methanol": ("C", "O", 1.43, ["H", "H", "H"], ["H"]),
        "hydrazine": ("N", "N", 1.45, ["H", "H"], ["H", "H"]),
        "CH2ClCHFCl": ("C", "C", 1.53, ["H", "H", "Cl"], ["Cl", "H", "F"]),
    }[name]
    symbols = [left, right, *first, *second]
    lengths = {"Cl": 1.78, "F": 1.36, "H": 1.09}
    angle = 2 * np.pi / 3

    def geometry(phi):
        separation = length + 0.01 * np.cos(3 * phi)
        xyz = [[0, 0, 0], [separation, 0, 0]]
        for side, group in enumerate((first, second)):
            for k, atom in enumerate(group):
                theta = k * angle + side * phi
                r = 0.96 if side and right == "O" else lengths[atom]
                radius = r * np.sqrt(8) / 3
                xyz.append(
                    [
                        side * separation + (2 * side - 1) * r / 3,
                        radius * np.cos(theta),
                        radius * np.sin(theta),
                    ]
                )
        return np.array(xyz) * ANGSTROM_TO_BOHR

    # Distinct positive curvatures keep eigenvectors identifiable after
    # permutation. Vary the stiffness across the three test minima.
    hessian = np.diag(np.linspace(0.007, 0.015, 3 * len(symbols)) ** 2) * (1 + 0.05 * minimum)
    return dict(
        symbols=symbols,
        masses=mass_matrix_electron_masses(symbols)[:, 0],
        reference_bohr=geometry(np.pi / 3 + minimum * angle),
        hessian_mass_weighted=hessian,
        rotor_indices=[2, 0, 1, 2 + len(first)],
        path_geometries_bohr=[geometry(a) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)],
    )
