"""Run the pinned MulTaBench classifier with locally trained adapters."""

import runpy
import sys
from dataclasses import replace

if __name__ == "__main__":
    from multabench.baselines import kronecker

    at = sys.argv.index("--adapters")
    folder = sys.argv[at + 1]
    sys.argv = sys.argv[:at] + sys.argv[at + 2 :]
    kronecker.Kronecker9BAdapters.RECIPE = replace(
        kronecker.Kronecker9BAdapters.RECIPE, adapters=folder, adapters_revision=None
    )
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
