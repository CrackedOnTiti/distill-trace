"""Entry point for ``distill-trace`` installed with pip: runs the Rust command line."""

import sys

from . import _core


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    return _core.run_cli(["distill-trace", *args])


if __name__ == "__main__":
    sys.exit(main())
