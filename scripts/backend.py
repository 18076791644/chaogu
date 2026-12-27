"""Start from any directory with python -u scripts/backend.py stdio."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from dh.backend import main

    raise SystemExit(main())
