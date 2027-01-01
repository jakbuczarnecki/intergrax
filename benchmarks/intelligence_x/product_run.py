# © Artur Czarnecki. All rights reserved.

"""Start the harness of this checkout against the product package of another one.

``python -m benchmarks.intelligence_x.product_run baseline-run ... --product-root <checkout>``

The product has to be chosen before anything imports it, so this module imports only the
standard library. Every other directory that offers ``intergrax`` leaves the import path:
a module the named checkout lacks is an import error, never the harness checkout's copy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def bind(root: Path) -> None:
    others = [entry for entry in sys.path if not (Path(entry or ".").resolve() / "intergrax" / "__init__.py").is_file()]
    sys.path[:] = [str(root), *others]
    # The product checkout is only read.
    sys.dont_write_bytecode = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--product-root", type=Path, required=True)
    root = parser.parse_known_args(argv)[0].product_root.resolve()
    if "intergrax" in sys.modules or not (root / "intergrax" / "__init__.py").is_file():
        print("refused: the product root holds no intergrax package, or one is already imported", file=sys.stderr)
        return 2
    bind(root)
    from benchmarks.intelligence_x.__main__ import main as suite

    return suite(argv)


if __name__ == "__main__":
    sys.exit(main())
