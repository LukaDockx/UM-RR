"""Run the MeOOH example from its XYZ geometry and YAML input."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from UMRR import InitialConditionConfig, InitialConditionGenerator
from UMRR.reference import prepare_reference


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write the optimization input without running Q-Chem.",
    )
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    config = InitialConditionConfig.from_yaml(config_path)
    directory = config_path.parent
    # Use a local seed if supplied. Otherwise start from an idealized
    # methyl group and a gauche OOH group, in angstrom.
    with TemporaryDirectory() as tmp:
        seed = directory / "seed.xyz"
        if not seed.is_file():
            seed = Path(tmp) / "seed.xyz"
            seed.write_text("""7
MeOOH starting geometry
C   0.00  0.00  0.00
O   1.43  0.00  0.00
O   1.84  1.40  0.00
H  -0.36  1.03  0.00
H  -0.36 -0.51  0.89
H  -0.36 -0.51 -0.89
H   2.31  1.43  0.84
""")
        reference = prepare_reference(config, directory, seed, prepare_only=args.prepare_only)
    if args.prepare_only:
        print(f"Wrote optimization input: {reference}")
        return 0
    generator = InitialConditionGenerator(config, base_dir=directory, verbose=True)
    result = generator.run()
    print(f"Wrote {result.num_samples} initial conditions to {generator.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
