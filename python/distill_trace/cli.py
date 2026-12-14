"""Entry point for ``distill-trace`` installed with pip: runs the Rust command line."""

import signal
import sys

from . import _core


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["serve"] and "--help" not in args and "-h" not in args:
        # the server loop runs in Rust and never returns to Python, so Python's own
        # Ctrl+C handler would not get a chance to run: let the signal stop the process
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    return _core.run_cli(["distill-trace", *args])


if __name__ == "__main__":
    sys.exit(main())
