#!/usr/bin/env python
"""Run a prediction without installing the package: python predict.py <home> <away>."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from worldcup.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
