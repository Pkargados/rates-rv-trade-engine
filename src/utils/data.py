"""
Data paths resolved relative to the project root.

Using pathlib ensures no hardcoded absolute paths. Any module that needs
the NSS file imports NSS_FILE from here.
"""
from pathlib import Path

# Project root = two levels above this file (src/utils/data.py → src/ → project root)
PROJECT_ROOT = Path(__file__).parents[2]
DATA_DIR = PROJECT_ROOT / "data"
NSS_FILE = DATA_DIR / "feds200628.csv"
