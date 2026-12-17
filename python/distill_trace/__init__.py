"""distill-trace: provenance checks for models copied through a prediction API.

The watermark, statistics, fingerprints and reports are implemented in Rust
(``distill_trace._core``) and shared with the ``distill-trace`` command line, so the
Python API, the CLI and the experiments run the same code. :mod:`distill_trace.distill`
(the attacker side, PyTorch) is pure Python.
"""

from ._core import __version__
from .evidence import Evidence
from .fingerprint import idiosyncrasy, idiosyncratic_probes, shared_errors
from .verify import trigger_plan, triggers_needed, verify_watermark
from .watermark import KeyedWatermark, input_digest

__all__ = [
    "Evidence",
    "KeyedWatermark",
    "__version__",
    "idiosyncrasy",
    "idiosyncratic_probes",
    "input_digest",
    "shared_errors",
    "trigger_plan",
    "triggers_needed",
    "verify_watermark",
]
