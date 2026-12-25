UM-RR
=====

UM-RR generates quasiclassical initial conditions from a relaxed internal
rotor and independent anharmonic vibrations. It also calculates vibrational
partition functions from the saved potentials.

Install with Python 3.10 or newer::

    python -m pip install -e '.[plot]'

Run the MeOOH example
---------------------

The first command checks the settings. The second starts Q-Chem calculations
using up to eight cores::

    UMRR --check examples/MeOOH/config.yaml
    python examples/MeOOH/run.py

For a molecule with an existing reference frequency calculation, run
``UMRR config.yaml``. The program resolves paths relative to the YAML file.
It writes the ensemble to ``initial_conditions.json`` in ``paths.output_dir``.

Partition functions
-------------------

Add temperatures to the original configuration::

    partition:
      temperatures_kelvin: [100, 200, 298.15]

Run ``UMRR config.yaml --partition-only`` to write ``partition_functions.json``
from a saved model. Check ``boundary_checks_passed`` at each temperature.
The energy zero is the lowest electronic scan point. The default internal
symmetry divisor is one.

To include transverse zero-point energy along the rotor, set
``zpe_correction: qchem`` under ``relaxed_torsion``. For a saved model,
``UMRR config.yaml --prepare-zpe`` writes the frequency inputs. Run the
generated list with ``UMRR-qchem-run`` before using ``--partition-only``.

Tests
-----

Run ``python -m pip install -e '.[dev]'`` and ``python -m pytest``.
The tests generate their own data and run without Q-Chem.
