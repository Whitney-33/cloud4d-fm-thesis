"""Isolated, physically supervised conditional Gaussian Neural ODE experiment."""
import sys
from pathlib import Path
PACKAGE = Path(__file__).resolve().parent
DEPENDENCIES = PACKAGE / 'dependencies'
if str(DEPENDENCIES) not in sys.path:
    sys.path.insert(0, str(DEPENDENCIES))
