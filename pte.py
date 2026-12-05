"""Workspace entry point (also supports workspace-local pip --target .vendor)."""
import sys
from pathlib import Path

vendor = Path(__file__).parent / '.vendor'
if vendor.exists():
    sys.path.insert(0, str(vendor))
from paper_to_experiment.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
