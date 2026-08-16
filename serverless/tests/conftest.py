"""Test bootstrap: put the flat serverless scripts on sys.path.

`serverless/` is a directory of standalone scripts, not a package, so
`import bench_compare` only resolves once its parent is on the path. Mirrors
inference/tests/conftest.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
