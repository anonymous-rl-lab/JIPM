"""Isolate original baseline fitting and its imports from the other study tasks."""
from pathlib import Path
import sys
from fit_controls import controls

if __name__=='__main__':
    controls(Path(sys.argv[1])).to_csv(Path(sys.argv[2]),index=False)
