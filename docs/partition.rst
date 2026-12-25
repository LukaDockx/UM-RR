Vibrational partition functions and path ZPE
============================================

Saved models
------------

Point the YAML file at a directory containing ``basin_model.json`` and the
corresponding ``minimum_*.npz`` files. The following is a complete example
for a saved MeOOH model with two mirror-related wells::

    paths:
      output_dir: generated
    relaxed_torsion:
      enabled: true
      sample: true
      atom_indices: [1, 2, 3, 7]
    partition:
      temperatures_kelvin: [50, 100, 200, 298.15]
      symmetry_number: 1
      equivalent_basins: [[1, 2]]
      tail_tolerance: 0.000001

Run ``UMRR config.yaml --partition-only``. Paths are relative to the YAML file.
The saved model supplies the electronic curve, masses and coordinates. Keep
``basin_files.json`` together with any newly generated model so the files can
be checked against their hashes. Earlier paper archives remain readable.
For a rotor-free model omit the rotor settings and the equivalence groups.
For a fresh electronic calculation merge the partition settings into your
usual YAML and run ``UMRR config.yaml``.

What is summed
--------------

The energy zero is the lowest electronic scan point. One transverse level
includes its zero-point energy (ZPE) relative to the undisplaced cut.
For a positive temperature and a full turn of the rotor, the approximation is

.. math::

   Z_{\rm vib}=\frac{1}{\sigma}\sum_j e^{-\beta E_j}
       \sum_b P_{jb}\,e^{\beta\Delta_b}
       \prod_i \sum_n e^{-\beta\epsilon_{bin}}, \qquad
   P_{jb}=\int_{s\in b}|\chi_j(s)|^2\,ds.

Here beta is 1/(kT). The integrals split at the electronic barriers, including
the periodic seam, on the mass-weighted path. The default has zero offsets
and the electronic rotor eigenstates. A delocalized level contributes to every
basin that it occupies. Electronic well energies already enter the rotor.
For identical transverse spectra and zero offsets this reduces to the rotor
partition function times one transverse partition function. With no rotor
only the product of the mode sums remains.

For inequivalent wells this is an approximate thermal trace. It keeps a single
rotor basis and basin-local transverse spectra. It neglects changes in rotor
eigenfunctions due to excited transverse states, kinetic couplings and mixing
of transverse states between basins. Check its suitability if these effects
are large. In particular, a very favourable transverse free energy can amplify
a tiny tunnelling tail at low temperature and even reverse a predicted well
preference. The solver refines the rotor eigenvectors when reweighting could
amplify numerical noise. It warns if more than 1% of the trace comes from
state-specific basin probabilities below 1e-8. Even numerically converged
weights in this regime need validation against a more complete Hamiltonian.

The result covers vibrations including the internal rotor. Overall
rotation, translation, nuclear spin and electronic multiplicities are separate.

* ``symmetry_number`` divides the full-turn trace once. It defaults to 1.
  Set 3 for the conventional threefold internal symmetry divisor of CH3OH.
  Two distinct gauche wells in MeOOH do not imply a divisor of 2. A constant
  divisor cannot resolve nuclear-spin symmetry species at low temperature.
* ``equivalent_basins`` is optional. For independently computed symmetry
  partners it replaces the residual transverse free energies by their group
  mean at each temperature. This avoids amplifying small numerical differences
  at low temperature. Use disjoint, one-based groups in the order of the
  saved basins (increasing left barrier angle). It leaves the electronic
  path, rotor probabilities and individual mode curves unchanged. Omit it
  for inequivalent wells. Never infer symmetry from near-degeneracy alone.

Path-dependent correction
-------------------------

These options change the rotor used for both sampling and thermodynamics.
The default, ``relaxed_torsion.zpe_correction: none``, adds no electronic jobs.

* ``file`` reads ``relaxed_torsion.zpe_file``, a whitespace table of angle
  in degrees and **absolute total transverse ZPE in hartree**. Use the saved
  dihedral convention, atom ordering and masses. Supply at least four
  distinct points over the whole turn, omitting a repeated endpoint. Use
  sufficiently many points to resolve the barriers and check convergence.
* ``qchem`` in a normal run prepares one frequency calculation at each
  distinct relaxed knot in ``paths.scan_dir/rotor_zpe``. It uses the same
  template, charge, multiplicity, job limits and verified cache as the
  transverse scans. ``qchem.run_jobs: true`` allows dispatch. With dispatch
  disabled, run the generated ``jobs.txt`` via ``UMRR-qchem-run`` and resume.
  Offline ``--partition-only`` requires completed matching jobs for this option.

To prepare just these Hessians for an existing model, set
``zpe_correction: qchem`` and use the same electronic settings as the original
scan. Run ``UMRR config.yaml --prepare-zpe``. This writes the inputs and job
list without launching calculations. Run the list separately and then use
``UMRR config.yaml --partition-only`` to process the verified outputs.

For Q-Chem, the transverse ZPE is half the sum of the 3N-7 harmonic frequencies
in atomic units. At constrained stationarity the gradient is proportional to
the dihedral gradient. We approximate that multiplier by the derivative of
the periodic electronic spline with respect to angle in radians. We subtract
the multiplier times the Cartesian dihedral Hessian from the electronic
Hessian in consistent mass units, then restrict to fixed dihedral and remove
rigid motions. Unstable transverse modes stop the calculation. Check the
geometry and scan spacing in that case.

Let z(phi) be the periodic spline through the ZPEs minus its lowest knot
value. We diagonalize the rotor on V_rot + z with the original kinetic
operator. The local offset Delta_b is z at the basin's reference angle. It
is subtracted from the energy of a product state because the local anharmonic
levels already include the transverse ground energy. A constant ZPE profile
therefore reproduces the original result exactly. The sampled electronic
potential remains V_rot plus the one-mode cuts.

Ensembles and checks
--------------------

The paper's rotor-first proposal remains the default. At positive temperature
``sampling.basin_weighting: partition`` weights both the rotor level and
the conditional position along the path by the local transverse partition
factor including the offset. The fixed energy constraint can subsequently
change accepted populations. Partition functions are always calculated
directly from the quantum states before rejection.

``partition_functions.json`` reports the natural logarithm ``log_Z_vib``,
``Z_vib`` (null outside the floating-point range), rotor-only and weighted
basin populations, and the individual energies and integrals used. Inspect
``boundary_checks_passed`` and ``transverse_checks``. As in sampling, levels
below both cut endpoints are retained. If none qualify the finite-box levels
are reported with a failed check. Extend any cut with significant excluded
population or density near its edges. The adaptive tail bound covers only
uncomputed states on the finite grids. Check spatial convergence separately
by increasing ``schrodinger.grid_points`` and the electronic scan resolution.
